/* Per-record loop of the expert mixture, shared by the single-process and the Spark runs.
 * Experts: G SCDA-III balls and G logistic learners (one of each per RBF width), one linear
 * logistic learner, and "same as the previous label". Hedge weights combine their votes.
 * The SCDA update is the same as scda.process(variant=3). Built by fast.py with gcc. */
#include <math.h>
#include <string.h>

#define COEF 0.999
#define MAXH 128
#define MAXF 32
#define MAXE 64

typedef struct {
    int n, f, c, h, g;           /* records, numeric cols, categorical cols, RFF pairs, widths */
    const double *x;             /* n x f, scaled to [-1, 1] */
    const int *cat;              /* n x c, codes already offset into the count tables */
    const signed char *y;        /* labels, -1 / +1 */
    const double *omega;         /* g x h x (f + c) */
    const double *C;             /* g */
    double lr_rff, lr_lin, eta, prior;
    double *ball;                /* g x (2h + 2): w, s, r */
    double *beta;                /* g, out: how much of the starting centre survived */
    double *logit;               /* g x (2h + 1): weights, bias */
    double *linear;              /* f + c + 1 */
    double *hedge;               /* 2g + 2 log-weights */
    double *count;               /* table x 2: positives, total */
    int *last;                   /* previous label, 0 = none yet */
    signed char *pred;           /* out */
    signed char *votes;          /* out, optional: n x (2g + 2) */
} Job;

static void rff(const double *omega, const double *z, int d, int h, double *phi) {
    double norm = 1.0 / sqrt((double)h);
    for (int j = 0; j < h; j++) {
        double p = 0.0;
        for (int k = 0; k < d; k++) p += omega[j * d + k] * z[k];
        phi[j] = cos(p) * norm;
        phi[h + j] = sin(p) * norm;
    }
}

/* one SCDA-III step on ball [w, s, r]; m = y * <w, phi> */
static void scda_step(double *w, double *s, double *r, double *beta, const double *phi,
                      int dim, double y, double score, double C) {
    if (*s == 0.0) {
        for (int i = 0; i < dim; i++) w[i] = y * phi[i];
        *s = 1.0; *r = 0.0; *beta = 0.0;
        return;
    }
    double ww = 0.0;
    for (int i = 0; i < dim; i++) ww += w[i] * w[i];
    double base = 1.0 + 1.0 / C + ww + *s / C, m = y * score;
    double d_real = sqrt(fmax(base - 2 * m, 0.0)), d_mirror = sqrt(fmax(base + 2 * m, 0.0));
    double dmin = fmin(d_real, d_mirror), dmax = fmax(d_real, d_mirror), a, sign = 1.0;
    if (dmin > *r) {
        if (d_real <= d_mirror) {
            a = (1 - *r / d_real) / 2; *r = (d_real + *r) / 2;
        } else {
            double star = 4.0 / (dmax * dmax + 4.0 - dmin * dmin);
            a = *r >= star * dmax ? 1 - *r / dmax : 1 - star;
        }
    } else if (dmax > *r && d_mirror < d_real) {
        a = COEF / 2 + (COEF - 2) * *r / (2 * dmin);
        *r = COEF * (dmin + *r) / 2;
        sign = -1.0;
    } else {
        return;
    }
    for (int i = 0; i < dim; i++) w[i] = (1 - a) * w[i] + a * sign * y * phi[i];
    *s = (1 - a) * (1 - a) * *s + a * a;
    *beta *= 1 - a;
}

static double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }

void run(Job *job) {
    int f = job->f, c = job->c, d = f + c, h = job->h, g = job->g, dim = 2 * h;
    int experts = 2 * g + 2;
    double z[MAXF], phi[2 * MAXH], vote[MAXE];
    for (int k = 0; k < g; k++) job->beta[k] = 1.0;

    for (int i = 0; i < job->n; i++) {
        double y = job->y[i], target = y > 0 ? 1.0 : 0.0;
        for (int k = 0; k < f; k++) z[k] = job->x[i * f + k];
        for (int k = 0; k < c; k++) { /* log-odds of the label rate seen so far for this category */
            double *t = job->count + 2 * job->cat[i * c + k];
            double p = (t[0] + 0.5 * job->prior) / (t[1] + job->prior);
            z[f + k] = 0.5 * log(p / (1 - p));
        }

        /* test: every expert votes */
        double score[MAXE];
        for (int e = 0; e < g; e++) {
            double *w = job->ball + e * (dim + 2), *lw = job->logit + e * (dim + 1);
            rff(job->omega + e * h * d, z, d, h, phi);
            double a = 0.0, b = lw[dim];
            for (int j = 0; j < dim; j++) { a += w[j] * phi[j]; b += lw[j] * phi[j]; }
            score[e] = a;
            vote[e] = a >= 0 ? 1 : -1;
            vote[g + e] = b >= 0 ? 1 : -1;
            /* train (the votes above are already fixed) */
            scda_step(w, w + dim, w + dim + 1, job->beta + e, phi, dim, y, a, job->C[e]);
            double step = job->lr_rff * (target - sigmoid(b));
            for (int j = 0; j < dim; j++) lw[j] += step * phi[j];
            lw[dim] += step;
        }
        double b = job->linear[d];
        for (int k = 0; k < d; k++) b += job->linear[k] * z[k];
        vote[2 * g] = b >= 0 ? 1 : -1;
        vote[2 * g + 1] = *job->last >= 0 ? 1 : -1;

        if (job->votes)
            for (int e = 0; e < experts; e++) job->votes[i * experts + e] = (signed char)vote[e];

        double best = job->hedge[0];
        for (int e = 1; e < experts; e++) best = fmax(best, job->hedge[e]);
        double sum = 0.0;
        for (int e = 0; e < experts; e++) sum += exp(job->hedge[e] - best) * vote[e];
        job->pred[i] = sum >= 0 ? 1 : -1;

        /* train the rest */
        for (int e = 0; e < experts; e++) {
            if (vote[e] != y) job->hedge[e] -= job->eta;
            /* keep a floor so that an expert can come back after a drift */
            job->hedge[e] = fmax(job->hedge[e] - best, -6.0);
        }
        double step = job->lr_lin * (target - sigmoid(b));
        for (int k = 0; k < d; k++) job->linear[k] += step * z[k];
        job->linear[d] += step;
        for (int k = 0; k < c; k++) {
            double *t = job->count + 2 * job->cat[i * c + k];
            t[0] += target;
            t[1] += 1;
        }
        *job->last = job->y[i];
    }
}

/* The Hedge step of run(), on votes computed elsewhere (learners split across workers). */
void combine(int n, int experts, const signed char *votes, const signed char *y, double eta,
             double *hedge, signed char *pred) {
    for (int i = 0; i < n; i++) {
        const signed char *vote = votes + (long)i * experts;
        double best = hedge[0];
        for (int e = 1; e < experts; e++) best = fmax(best, hedge[e]);
        double sum = 0.0;
        for (int e = 0; e < experts; e++) sum += exp(hedge[e] - best) * vote[e];
        pred[i] = sum >= 0 ? 1 : -1;
        for (int e = 0; e < experts; e++) {
            if (vote[e] != y[i]) hedge[e] -= eta;
            hedge[e] = fmax(hedge[e] - best, -6.0);
        }
    }
}
