"""Builds the Word report from the project's result files.  python report/build_report.py <commit> [out.docx]"""
import json
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

P = Path(__file__).resolve().parents[1]
R, FIG, LOG = P / "results" / "tables", P / "results" / "figures", P / "results" / "logs"
commit = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else str(P / "docs" / "BD39_Project_Report.docx")
NAMES = ["electricity", "airlines", "sea", "hyperplane"]
NICE = {"electricity": "Electricity", "airlines": "Airlines", "sea": "SEA", "hyperplane": "Hyperplane"}

base = pd.read_csv(R / "baselines.csv").set_index("data")
part = pd.read_csv(R / "partitions.csv")
skew = pd.read_csv(R / "batch_skew.csv")
spark = pd.read_csv(R / "spark.csv")
drift = pd.read_csv(R / "drift_detection.csv")
adaptive = pd.read_csv(R / "adaptive.csv")
ad_spark = pd.read_csv(R / "adaptive_spark.csv")
fa = pd.read_csv(R / "fast_accuracy.csv").set_index("data")
speed = pd.read_csv(R / "fast_speed.csv")
earlier = pd.read_csv(R / "fast_speed_earlier_session.csv")


def ratios(frame):
    m = frame.groupby(["engine", "partitions"]).records_per_s.median()
    return {k: m[("spark", k)] / m[("one process", 1)] for k in (2, 4, 8, 16)}


now, before = ratios(speed), ratios(earlier)
lo_now, hi_now = min(now[k] for k in (4, 8, 16)), max(now[k] for k in (4, 8, 16))
lo_before, hi_before = min(before[k] for k in (4, 8, 16)), max(before[k] for k in (4, 8, 16))
alone = pd.read_csv(R / "scda_one_process.csv")
params = json.loads((R / "params.json").read_text())
fparams = json.loads((R / "fast_params.json").read_text())
audit = (R / "audit.txt").read_text()
pc = lambda v: f"{100 * v:.1f}"
split = pd.read_csv(R / "split_accuracy.csv").set_index("data")
fresh = pd.read_csv(R / "split_fresh.csv")
ssp = pd.read_csv(R / "split_speed.csv")
rate = ssp.groupby(["panel", "engine"]).records_per_s.median()
# speed-up of each trial: Spark against one process, same panel
first = pd.read_csv(R / "split_speed_first_session.csv")
rate1 = first.groupby(["panel", "engine"]).records_per_s.median()
salone = pd.read_csv(R / "split_scda_one_process.csv").records_per_s
per_trial = pd.concat([first.assign(session=1), ssp.assign(session=2)]).pivot(
    index=["panel", "session", "trial"], columns="engine", values="records_per_s")
gain = (per_trial["spark"] / per_trial["one process"]).groupby("panel").agg(["min", "max"])
over = lambda panel: f"{gain['min'][panel]:.1f} to {gain['max'][panel]:.1f}"
fmean = fresh.groupby("data")[["paper_scda3", "data_split_8", "learner_split_3", "learner_split_12"]].mean()
wins = {(n, k): int((g[k] > g.paper_scda3).sum()) for n, g in fresh.groupby("data")
        for k in ("data_split_8", "learner_split_3", "learner_split_12")}


def accuracy(name, how, rule, K=8):
    row = part[(part.data == name) & (part["assign"] == how) & (part.rule == rule) & (part.K == K)]
    return float(row.accuracy.iloc[0])


d = docx.Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.9))
normal = d.styles["Normal"]
normal.font.name, normal.font.size = "Times New Roman", Pt(12)
normal.paragraph_format.space_after = Pt(10)
normal.paragraph_format.line_spacing = 1.5
BLACK = RGBColor(0, 0, 0)
def font(style, size, bold=None):
    """One typeface, always black; the theme fonts and colours of the default template are removed."""
    s = d.styles[style]
    s.font.name, s.font.size, s.font.color.rgb = "Times New Roman", Pt(size), BLACK
    if bold is not None:
        s.font.bold = bold
    fonts = s.element.rPr.rFonts
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + a), None)
    fonts.set(qn("w:eastAsia"), "Times New Roman")


font("Normal", 12)
font("Heading 1", 14, True)
font("Heading 2", 12, True)
for name in ("List Bullet", "List Number"):
    font(name, 12)
    d.styles[name].paragraph_format.space_after = Pt(5)
for name, before, after in (("Heading 1", 22, 12), ("Heading 2", 16, 8)):
    d.styles[name].paragraph_format.space_before = Pt(before)
    d.styles[name].paragraph_format.space_after = Pt(after)
    d.styles[name].paragraph_format.line_spacing = 1.3
for level, indent in ((1, 0.0), (2, 0.3)):
    s = d.styles.add_style(f"toc {level}", WD_STYLE_TYPE.PARAGRAPH)
    s.element.get_or_add_rPr().get_or_add_rFonts()
    font(f"toc {level}", 11, level == 1)
    s.paragraph_format.left_indent, s.paragraph_format.space_after = Inches(indent), Pt(0)
    s.paragraph_format.line_spacing = 1.0
    s.paragraph_format.tab_stops.add_tab_stop(Inches(6.4), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

# black border on every page
border = OxmlElement("w:pgBorders")
border.set(qn("w:offsetFrom"), "page")
for side in ("top", "left", "bottom", "right"):
    e = OxmlElement("w:" + side)
    for k, v in (("val", "single"), ("sz", "12"), ("space", "24"), ("color", "000000")):
        e.set(qn("w:" + k), v)
    border.append(e)
sec._sectPr.find(qn("w:pgMar")).addnext(border)
sec.different_first_page_header_footer = True  # no page number on the cover

# IEEE-style numbered citations, numbered in order of first use
SOURCES = {
    "hu": 'L. Hu, W. Li, Y. Lu, and C. Hu, "Scalable concept drift adaptation for stream data mining," Complex & Intelligent Systems, vol. 10, no. 5, pp. 6725-6743, 2024, doi: 10.1007/s40747-024-01524-x.',
    "survey": 'J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," ACM Computing Surveys, vol. 46, no. 4, pp. 1-37, 2014, doi: 10.1145/2523813.',
    "preq": 'J. Gama, R. Sebastião, and P. P. Rodrigues, "On evaluating stream learning algorithms," Machine Learning, vol. 90, no. 3, pp. 317-346, 2013, doi: 10.1007/s10994-012-5320-9.',
    "zhang": 'B. Zhang, J. Lu, Y. Song, and G. Zhang, "A multistream concept drift handling framework via data sharing," IEEE Trans. Cybernetics, vol. 55, no. 12, pp. 5989-6000, 2025, doi: 10.1109/TCYB.2025.3605663.',
    "wang": 'K. Wang, J. Lu, and A. Liu, "Adaptive information fusion-based concept drift learning for evolving multiple data streams," IEEE Trans. Knowledge and Data Engineering, vol. 37, no. 12, pp. 6863-6876, 2025, doi: 10.1109/TKDE.2025.3610184.',
    "chen": 'X. Chen, S. Wang, T. Zhang, G. Yang, and Y. Yang, "Virtual concept drift detection and adaptation in federated data stream learning," Int. J. Data Science and Analytics, vol. 21, no. 1, art. 46, 2025, doi: 10.1007/s41060-025-00953-2.',
    "tsang": 'I. W. Tsang, J. T. Kwok, and P.-M. Cheung, "Core vector machines: Fast SVM training on very large data sets," J. Machine Learning Research, vol. 6, pp. 363-392, 2005.',
    "hedge": 'Y. Freund and R. E. Schapire, "A decision-theoretic generalization of on-line learning and an application to boosting," J. Computer and System Sciences, vol. 55, no. 1, pp. 119-139, 1997, doi: 10.1006/jcss.1997.1504.',
    "cervantes": 'J. Cervantes, X. Li, W. Yu, and K. Li, "Support vector machine classification for large data sets via minimum enclosing ball clustering," Neurocomputing, vol. 71, no. 4-6, pp. 611-619, 2008, doi: 10.1016/j.neucom.2007.07.028.',
    "liu": 'F. Liu, X. Huang, Y. Chen, and J. A. K. Suykens, "Random features for kernel approximation: A survey on algorithms, theory, and beyond," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 44, no. 10, pp. 7128-7148, 2022, doi: 10.1109/TPAMI.2021.3097011.',
    "zaharia": 'M. Zaharia et al., "Apache Spark: A unified engine for big data processing," Communications of the ACM, vol. 59, no. 11, pp. 56-65, 2016, doi: 10.1145/2934664.',
    "moa": 'A. Bifet, G. Holmes, R. Kirkby, and B. Pfahringer, "MOA: Massive online analysis," J. Machine Learning Research, vol. 11, pp. 1601-1604, 2010.',
}
cited = []


def cite(*keys):
    for k in keys:
        assert k in SOURCES, k
        if k not in cited:
            cited.append(k)
    return ", ".join(f"[{cited.index(k) + 1}]" for k in keys)


# page number in the footer
foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
foot._p.append(field)

H1 = lambda t: d.add_heading(t, 1)
H2 = lambda t: d.add_heading(t, 2)
T = d.add_paragraph
count = {"Figure": 0, "Table": 0}


def bullets(*items, style="List Bullet"):
    for i in items:
        d.add_paragraph(i, style=style)


def centre(text, bold=False, size=11):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold, r.font.size = bold, Pt(size)


def table(caption, rows, widths):
    count["Table"] += 1
    p = T()
    p.add_run(f"Table {count['Table']}. {caption}").bold = True
    p.paragraph_format.keep_with_next = True
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.width = Inches(widths[j])
            c.text = str(v)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            for r in p.runs:
                r.font.size, r.bold = Pt(10), i == 0
    T()


def figure(name, caption, width=6.3):
    count["Figure"] += 1
    d.add_picture(str(FIG / f"{name}.png"), width=Inches(width))
    p = d.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    centre(f"Figure {count['Figure']}. {caption}", size=10)


def code(text):
    for line in text.strip("\n").split("\n"):
        p = d.add_paragraph()
        p.paragraph_format.space_after = 0
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.left_indent = Inches(0.3)
        r = p.add_run(line)
        r.font.name, r.font.size = "Courier New", Pt(9)
    T()


# ------------------------------------------------------------------ cover
def cover(text, size, bold=False, before=0, after=12):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f = p.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), 1.15
    r = p.add_run(text)
    r.bold, r.font.size = bold, Pt(size)


d.add_picture(str(P / "assets" / "amrita_chennai_logo.png"), width=Inches(4.6))
d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
cover("Department of Computer Science and Engineering", 18, before=30, after=24)
cover("22AIE312 - Big Data Analytics", 15, True)
cover("Project Report", 14, True, after=36)
cover("Distributed Drift-Adaptive Stream Classification on Spark Structured Streaming with SCDA as Baseline",
      20, True, after=60)
cover("Team 39", 14, True, after=8)
cover("Prajesh K (CH.SC.U4AIE24055)", 13, after=4)
cover("Sri Raghava P (CH.SC.U4AIE24081)", 13)
d.add_page_break()

cover("Table of Contents", 14, True)
toc = d.add_paragraph()
for kind, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z'), ("separate", None), (None, "Contents"), ("end", None)):
    r = toc.add_run()._r
    if kind:
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
    else:
        e = OxmlElement("w:instrText" if text.startswith("TOC") else "w:t")
        e.text = text
    r.append(e)
d.add_page_break()

H1("Abstract")
T("Data that arrives continuously often changes its behaviour over time, which is called concept drift. "
  "Scalable Concept Drift Adaptation (SCDA) handles this with a single learner that keeps one enclosing ball. "
  "This project reproduces SCDA and runs it in parallel on Apache Spark Structured Streaming with HDFS, "
  "merging the partition models at every micro-batch. Splitting the stream into time slices and averaging "
  "the models keeps accuracy close to one learner up to 8 partitions, while a merge rule that guarantees "
  "enclosure lowers accuracy badly. Partitioning did not make SCDA meaningfully faster. As an extension, a "
  f"weighted mixture of small online learners raised accuracy on Airlines from {pc(fa.paper_scda3['airlines'])}% "
  f"to {pc(fa.mixture_K8['airlines'])}% and on a long stream ran "
  f"{lo_now:.1f} to {hi_now:.1f} times faster on Spark (4 to 16 partitions) than the same model in one process, "
  "with no consistent speed lead over SCDA alone. "
  "A second extension splits the learners across Spark tasks instead of the data: it gives practically the same "
  f"predictions as one process and ran {over('12 widths')} times faster than one process for a 12-width panel. "
  "Every number in this report comes from runs of the code in the repository.")

# ------------------------------------------------------------------ 1
H1("1. Problem ID")
table("Project identification", [
    ["Item", "Detail"], ["Problem ID", "BD-39"],
    ["Base paper", "Hu, Li, Lu and Hu, Scalable concept drift adaptation for stream data mining, Complex & Intelligent Systems, 2024 " + cite("hu")],
    ["Limitation in base paper", "SCDA is a single-pass, single-learner method. It is not implemented in a distributed stream engine where data arrives across partitions."],
    ["Problem statement", "Run SCDA's enclosing-ball updates in parallel on Spark partitions, merge the partial models at every micro-batch, and study accuracy against throughput."],
    ["Syllabus units", "Unit 3 and Unit 4"]], [1.6, 4.8])
H2("1.1 Objectives")
bullets("Reproduce SCDA on a single learner.", "Build partition-local learners on Spark Structured Streaming.",
        "Define and compare rules that merge the local models.", "Measure accuracy, throughput and latency.",
        "Extension: try to improve accuracy and speed with a mixture of online learners.",
        "Extension: split the learners, not the data, so that no learner misses any record.")
H2("1.2 Background in simple words")
table("Key terms", [["Term", "Meaning"],
      ["Data stream", "Records that keep arriving and are processed once."],
      ["Concept drift", "The relation between the inputs and the answer changes over time " + cite("survey") + "."],
      ["Prequential evaluation", "Predict each record first, then learn from its true label " + cite("preq") + "."],
      ["Micro-batch", "A small group of records that Spark processes together."],
      ["Partition", "The part of a micro-batch handled by one parallel task."],
      ["Enclosing ball", "A centre and a radius that summarise what the learner has seen."]], [1.8, 4.6])

# ------------------------------------------------------------------ 2
H1("2. Related work")
T("The full survey of 20 articles was submitted separately. The studies closest to this project are:")
table("Related work", [["Study", "Idea", "What it does not cover"],
      ["Hu et al. (2024), SCDA " + cite("hu"), "Ball that can grow, move or shrink as the stream drifts", "One learner; no distributed execution"],
      ["Zhang et al. (2025) " + cite("zhang"), "Streams share weighted data to handle drift", "No ball model to merge"],
      ["Wang et al. (2025), AIF-CD " + cite("wang"), "Information fusion across multiple drifting streams", "Not run on a stream engine"],
      ["Chen et al. (2025), FL-HVD " + cite("chen"), "Virtual drift detection and adaptation in federated learning", "Aggregates models, not balls"],
      ["Tsang et al. (2005), Core VM " + cite("tsang"), "SVM training as an enclosing-ball problem, using core-sets", "Stored data, no drift"],
      ["Cervantes et al. (2008) " + cite("cervantes"), "Enclosing-ball clustering to train an SVM on large data", "Static data, no drift"]], [1.7, 2.6, 2.1])
T("This project therefore does not claim the first per-batch model merge or the first distributed enclosing-ball "
  "SVM; earlier work exists on both. Only journal articles are listed here. A quick search found no earlier work "
  "that runs SCDA in parallel; this was not a systematic review.")

# ------------------------------------------------------------------ 3
H1("3. Methodology")
H2("3.1 Block diagram")
figure("block_pipeline", "Distributed pipeline", 5.4)
H2("3.2 Base learner: SCDA")
T("SCDA " + cite("hu") + " turns two-class classification into a minimum enclosing ball problem " + cite("tsang") + ". The ball's centre c is a point in "
  "feature space and r is its radius. For a new record x the prediction is the sign of <w, phi(x)>, where w is "
  "the feature part of the centre and phi is the feature map. After the true label y is known, the distance from "
  "the centre to the record is")
code("d^2 = 1 + 1/C + |w|^2 + s/C - 2 y <w, phi(x)>")
T("Here C is the SVM penalty and s is the squared norm of the slack part of the centre. The mirror point is the "
  "same record with the opposite label. SCDA compares both distances with the radius and then grows, moves or "
  "shrinks the ball, or leaves it unchanged. No past record is stored.")
table("SCDA variants", [["Variant", "What it does when a record does not fit the ball"],
      ["SCDA-I", "Enlarges the ball in the same way as StreamSVM, as described in " + cite("hu") + "."],
      ["SCDA-II", "Enlarges the radius as little as possible."],
      ["SCDA-III", "Keeps the radius and moves the centre as little as possible."],
      ["All three", "Shrink the ball when only the mirror point lies inside it."]], [1.3, 5.1])
H2("3.3 A fixed-size model")
T("A normal kernel model grows with the data. We replace the kernel by 100 pairs of random Fourier features " + cite("liu") + ", "
  "which keeps k(x, x) = 1 as SCDA requires. The model is then only w (200 numbers), s and r, about 1.6 KB, "
  "whatever the length of the stream. This small size is what makes it cheap to send between Spark workers.")
H2("3.4 Distributed execution")
bullets("Records are written to HDFS as parquet files, one set per micro-batch.",
        "Apache Spark " + cite("zaharia") + " Structured Streaming reads them and, for each micro-batch, broadcasts the current model.",
        "The batch is split across K partitions. Each partition predicts and then learns, record by record.",
        "The driver merges the K local models.",
        "The merged model is checkpointed to HDFS before the batch is committed, so a restarted job continues from it.",
        style="List Number")
table("Ways of splitting a micro-batch", [["Method", "Each partition receives"],
      ["Time slices (default)", "A contiguous block of records in arrival order"],
      ["Interleaved", "Every K-th record"], ["Feature skew", "A range of one input feature"]], [1.9, 4.5])
H2("3.5 Merge rules")
T("All partitions start a batch from the same ball, and each new record has its own slack axis. Because of this "
  "the distance between any two local balls can be computed exactly without exchanging raw data.")
table("Merge rules", [["Rule", "New centre", "New radius"], ["mean (default)", "sample-weighted average", "weighted average"],
      ["recency", "later slices count double", "weighted"], ["enclose", "minimum enclosing centre", "encloses every local ball"],
      ["recentre", "minimum enclosing centre", "weighted average"]], [1.5, 2.5, 2.4])
T("For the enclose rule the radius is R = max over partitions of (|c - c_k| + r_k). By the triangle inequality "
  "the merged ball contains every local ball. The guarantee is about the local balls, not about every past record.")
H2("3.6 Extension: weighted mixture of online learners")
figure("block_mixture", "The expert mixture", 5.6)
table("The eight experts", [["Expert", "Count", "Idea"],
      ["SCDA-III", "3", "Three widths of the RBF kernel"],
      ["Logistic learner on random features", "3", "Same features, trained by stochastic gradient descent"],
      ["Linear logistic learner", "1", "Uses the raw inputs"],
      ["Previous label", "1", "Predicts the last answer seen"]], [2.6, 0.7, 3.1])
T("The Hedge method " + cite("hedge") + " combines the votes. Each mistake lowers an expert's weight by a fixed factor, and a floor "
  "keeps every expert able to recover after a drift. On Airlines the airline, both airports, flight number and "
  "route are added, each encoded as the delay rate observed so far. The record loop is written in C and used by "
  "both the single-process and the Spark runs. Merging averages the weights and adds the category counts exactly.")
H2("3.7 Splitting the learners instead of the data")
T("In the pipeline above each worker sees only part of the data. Here every Spark task receives every record of "
  "the micro-batch, in order, but holds only the learners of one kernel width (one SCDA-III and one logistic "
  "learner). The linear learner and the previous label are computed alongside. Each task returns its votes and the "
  "driver applies the Hedge method record by record. Learner states are never merged. We tested the 3 widths used "
  "above and 12 widths spaced evenly on a logarithmic scale from 0.05 to 4, fixed before any score was looked at.")
figure("block_split", "Learners split across Spark tasks", 5.6)
T("This is a known way of running an ensemble in parallel, not a new algorithm. The implementation is a prototype: "
  "plain Spark tasks reading local files, without Structured Streaming or checkpoints.")
H2("3.8 Drift alarm and self-adjusting merging")
T("We also tested raising an alarm when a batch looks unusual compared with recent batches, using either the "
  "error rate or the disagreement between partition models. After an alarm the batch is merged 8 times instead of once.")

# ------------------------------------------------------------------ 4
H1("4. Dataset")
table("Datasets", [["Dataset", "Records", "Inputs", "Positive class", "Source"],
      ["Electricity", "45,312", "8 numeric", "UP, 42.5%", "https://www.openml.org/d/151"],
      ["Airlines", "539,383", "4 numeric, +5 categorical in the extension", "Delayed, 44.5%", "https://www.openml.org/d/1169"],
      ["SEA", "100,000", "3 numeric", "35.7%", "data.py, concept as in " + cite("moa")],
      ["Hyperplane", "100,000", "10 numeric", "50.1%", "data.py, concept as in " + cite("moa")]], [1.0, 0.7, 1.45, 0.95, 2.3])
H2("4.1 Description")
bullets("Electricity: predict whether an electricity market price goes up or down. Inputs include date, day, period, prices, demands and transfer.",
        "Airlines: predict whether a flight is delayed. Numeric inputs are flight number, day of week, time and length.",
        "SEA: artificial data with three inputs. The label depends on whether the first two add up to more than a threshold, and the threshold changes suddenly three times.",
        "Hyperplane: artificial data with ten inputs where the decision boundary rotates slowly. The speed test generates 2,000,000 records of it.")
figure("stream_labels", "Share of positive labels along each stream (dashed lines mark the SEA changes)")
T("The curves move over time, especially for SEA, which shows that the streams are not stationary.")
H2("4.2 Preprocessing")
bullets("Labels are mapped to -1 and +1.",
        "Numeric inputs are scaled to [-1, 1] with each stream's minimum and maximum. This looks ahead slightly; scaling with the first 10% only did not lower accuracy.",
        "Records keep their original order. Airlines is in time order apart from 36 small steps back in 539,383 rows.",
        "Categorical values are encoded only from labels seen earlier.",
        "Each micro-batch is written as parquet files and uploaded to HDFS.")

# ------------------------------------------------------------------ 5
H1("5. Experimental setup")
table("Hardware and software", [["Component", "Configuration"], ["Processor", "Intel Core i9-13900H, 20 logical cores"],
      ["Environment", "Windows 11, WSL2 Ubuntu 26.04, about 8 GB memory"], ["Storage", "Hadoop 3.5.0 HDFS, single node"],
      ["Engine", "Spark 3.5.10 Structured Streaming, local mode"],
      ["Software", "Java 17, Python 3.11, NumPy 2.4.6, pandas 2.3.3, PyArrow 27.0.0, GCC 15"]], [1.6, 4.8])
table("Settings chosen on the first 10% of each stream",
      [["Stream", "C", "RBF width", "Mixture: random-feature rate", "linear rate", "Hedge rate"]] +
      [[NICE[n], params[n]["C"], params[n]["gamma"], fparams[n]["lr_rff"], fparams[n]["lr_lin"], fparams[n]["eta"]] for n in NAMES],
      [1.3, 0.6, 0.9, 1.7, 0.95, 0.95])
H2("5.1 Protocol and metrics")
T("Evaluation is prequential " + cite("preq") + ": every record is predicted before its label is used.")
table("Metrics", [["Metric", "Meaning"], ["Accuracy", "Share of correct predictions; error rate = 1 - accuracy"],
      ["Throughput", "Records processed per second"], ["Latency", "Time for one micro-batch (median and 95th percentile)"],
      ["Merge time", "Time to merge the partition models"], ["Worker memory", "Peak memory of a Python worker"]], [1.6, 4.8])
H2("5.2 How to run")
code("./setup.sh\n./run.sh data.py\n./run.sh experiments.py accuracy\n./run.sh experiments.py spark\n"
     "./run.sh drift_experiments.py\n./run.sh fast_experiments.py\n./run.sh fast_experiments.py spark\n"
     "./run.sh split_learners.py\n./run.sh audit.py\n./run.sh speed_scda.py\n./run.sh make_figures.py\npython report/build_report.py <commit>")
H2("5.3 Correctness checks")
T("Three test programs check the code. Their actual output from the final run is shown below. They use small "
  "random inputs, so the accuracies they print are not project results.")
for name in ("test_scda.py", "test_fast.py", "test_recovery.py"):
    lines = [l for l in (LOG / f"{name}.txt").read_text().splitlines()
             if re.match(r"(recency|recovery|all checks)", l)]  # result lines only
    code(f"$ ./run.sh {name}\n" + "\n".join(lines[-4:]))
bullets("The fixed-size model matches a direct calculation that stores all slack values, and one partition equals sequential learning.",
        "The enclosing merge contains every local ball.", "The C loop matches the Python SCDA-III.",
        "Splitting the learners gives the same votes; at most a rare rounding tie changes a final prediction.",
        "A run stopped by a crash and restarted from its checkpoint gives the same predictions.")

# ------------------------------------------------------------------ 6
H1("6. Results and discussion")
H2("6.1 Reproducing SCDA with one learner")
table("Accuracy (%) on the whole stream, our rebuild",
      [["Stream", "Previous label", "StreamSVM", "SCDA-I", "SCDA-II", "SCDA-III"]] +
      [[NICE[n]] + [pc(base[k][n]) for k in ("previous_label", "StreamSVM", "SCDA-I", "SCDA-II", "SCDA-III")] for n in NAMES],
      [1.3, 1.1, 1.0, 0.9, 0.9, 0.9])
figure("baselines", "Single-learner accuracy")
T("All SCDA variants are far better than StreamSVM, which can only enlarge its ball. On Electricity and Airlines "
  "SCDA is about as good as repeating the previous label, so those two streams are strongly dependent on recent answers.")
paper = {"Electricity": (17.63, 17.81, 16.23), "Hyperplane": (16.73, 16.74, 13.71), "SEA (sudden)": (2.29, 2.32, 1.73)}
ours = {"Electricity": "electricity", "Hyperplane": "hyperplane", "SEA (sudden)": "sea"}
table("Error rate (%): base paper's reported values and our rebuild",
      [["Stream", "Paper I", "Paper II", "Paper III", "Ours I", "Ours II", "Ours III"]] +
      [[k, *v, *[f"{100 * (1 - base[c][ours[k]]):.2f}" for c in ("SCDA-I", "SCDA-II", "SCDA-III")]] for k, v in paper.items()],
      [1.4, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
T("These two sets of numbers are not like-for-like. The paper does not state its kernel or C, we tuned ours on the "
  "first 10% of each stream, and its synthetic streams have 10,000 records from a different generator while ours have "
  "100,000. So this table shows that the rebuild behaves sensibly, not that it beats the paper. The paper did not test Airlines.")

H2("6.2 Merging partition models")
table("SCDA-III accuracy (%), 8 partitions, micro-batch 1,000",
      [["Stream", "One learner", "Time slices + mean", "Interleaved + mean", "Time slices + enclose"]] +
      [[NICE[n], pc(accuracy(n, "rr", "mean", 1)), pc(accuracy(n, "block", "mean")), pc(accuracy(n, "rr", "mean")),
        pc(accuracy(n, "block", "enclose"))] for n in NAMES], [1.2, 1.1, 1.35, 1.35, 1.35])
figure("merge_rules", "Effect of merge rule and splitting method")
bullets("Time slices with simple averaging stay close to one learner.",
        "Interleaving loses a lot on Electricity, because each partition no longer sees consecutive records.",
        "The enclosing rule is the worst, although it is the only one with a guarantee.")
figure("partitions_block", "Accuracy against partitions, time slices")
figure("partitions_interleaved", "Accuracy against partitions, interleaved records")
figure("radius", "Final ball radius against partitions")
T("The radius chart explains the enclosing rule: its ball grows with the number of partitions while the other "
  "rules keep it almost constant. The recentre rule uses the same centre but an averaged radius and behaves like "
  "the mean rule, so the large radius is the cause. An oversized ball makes most records appear to fit, and the learner stops updating.")
T("Merging itself adds little. From audit.py, 8 partitions, micro-batch 1,000:")
section = lambda i: re.split(r"(?m)^(?=\d\. )", audit)[i]
rows = []
for n in NAMES:
    found = dict(re.findall(r"'([^']+)': ([\d.]+)", re.search(rf"{n} (\{{.*\}})", section(1)).group(1)))
    rows.append([NICE[n]] + [pc(float(found[k])) for k in ("mean", "last slice only", "no merge")])
table("Does merging help? Accuracy (%)", [["Stream", "Merge by mean", "Keep last slice only", "Never merge"]] + rows,
      [1.6, 1.6, 1.6, 1.6])

H2("6.3 Micro-batch size and feature skew")
figure("batch_size", "Accuracy against micro-batch size for three splitting methods (mean rule)")
T("Time slices and feature skew give similar results on most streams, while interleaving is clearly worse on "
  "Electricity and Airlines. The effect of batch size is small compared with the effect of the splitting method.")

H2("6.4 Speed of distributed SCDA")
s = spark[spark.data != "electricity"]
rows = [["Stream, batch size", "1", "2", "4", "8", "16"]]
for (name, batch), g in s.groupby(["data", "batch"]):
    g = g.sort_values("K")
    rows.append([f"{NICE[name]}, {batch:,}"] + [f"{v / 1000:.1f}" for v in g.events_per_s])
    rows.append(["   median latency (s)"] + [f"{v / 1000:.1f}" for v in g.latency_ms_p50])
table("Throughput (thousand records/s) by number of partitions", rows, [2.0, 0.85, 0.85, 0.85, 0.85, 0.85])
figure("spark_throughput", "Throughput of distributed SCDA")
figure("spark_latency", "Micro-batch latency")
figure("spark_merge_time", "Time spent merging")
T(f"More partitions do not make SCDA meaningfully faster: each record is cheap and Spark's fixed cost per "
  f"micro-batch dominates. Merging takes at most {s.merge_ms.max():.1f} ms and worker memory stays below "
  f"{s.worker_rss_mb.max():.0f} MB, so neither is the bottleneck. Each point is a single run, "
  f"so small differences should not be read as trends.")

H2("6.5 Drift alarm and self-adjusting merging")
rows = []
for (stream, noise), g in drift[drift.drifts > 0].groupby(["stream", "noise"]):
    v = g.set_index("signal")
    rows.append([stream, f"{noise:.0%}", f"{v.detected['error']}/45", int(v.false_alarms['error']),
                 f"{v.detected['spread']}/45", int(v.false_alarms['spread'])])
table("Drift detection", [["Drift type", "Label noise", "Error rate: found", "false alarms", "Disagreement: found", "false alarms"]] + rows,
      [1.1, 0.9, 1.15, 0.9, 1.35, 0.9])
figure("drift_detection", "Drifts detected by the two signals")
T("The plain error rate detects more drifts than the disagreement between partitions in every case, so our idea "
  "of using disagreement as the alarm did not work.")
figure("adaptive_merging", "Merging policies, micro-batch 1,000")
table("Merging policies on Spark, micro-batch 2,000", [["Stream", "Policy", "Accuracy (%)", "Records/s", "Merges"]] +
      [[NICE[r.data], r.policy, pc(r.accuracy), f"{r.events_per_s:,.0f}", r.merges] for r in ad_spark.itertuples()],
      [1.3, 1.6, 1.1, 1.1, 0.9])
w = adaptive.pivot_table(index=["data", "batch"], columns="policy", values="accuracy")
change = 100 * (w["fixed 8"] - w["fixed 1"])
T(f"Merging 8 times in every batch changed accuracy by {change.min():.1f} to +{change.max():.1f} points and was "
  "several times slower on Spark. Merging once per batch is enough.")

H2("6.6 Extension: accuracy of the mixture")
table("Accuracy (%) on the last 90% of each stream",
      [["Stream", "Previous label", "SCDA-III", "Mixture, 1 partition", "Mixture, 8 partitions"]] +
      [[NICE[n], pc(fa.previous_label[n]), pc(fa.paper_scda3[n]), pc(fa.mixture_K1[n]), pc(fa.mixture_K8[n])] for n in NAMES],
      [1.3, 1.15, 1.1, 1.4, 1.4])
figure("mixture_accuracy", "SCDA-III and the mixture")
figure("accuracy_over_time", "Accuracy along each stream in 100 windows (dashed lines mark the SEA changes)")
T("On Airlines the mixture stays above SCDA-III for almost the whole stream. On SEA both learners recover quickly "
  "after each change. On Electricity and Hyperplane the two curves are close.")
figure("mixture_partitions", "Mixture accuracy against partitions (axes start at zero)")
H2("6.7 How reliable is the gain?")
figure("mixture_settings", "All 27 learning-rate settings against SCDA-III")
figure("fresh_seeds", "Synthetic streams with seeds never used in design or tuning")
figure("mixture_without_scda", "Mixture with and without the SCDA experts")
bullets(f"Airlines: the gain holds under every setting. With numeric columns only the mixture scores {pc(fa.mixture_K1_numeric_only['airlines'])}%, so about half of the gain comes from the extra columns.",
        "Electricity: the gain is about 1 point, and the worst setting only matches SCDA.",
        "Synthetic data: on new seeds with 8 partitions the mixture did not beat SCDA on SEA and only sometimes on Hyperplane.",
        "SCDA experts add almost nothing to the mixture; the gain comes from the logistic learners and the extra columns.")

H2("6.8 Speed of the mixture")
g = speed.groupby(["engine", "partitions"]).agg(rate=("records_per_s", "median"), low=("records_per_s", "min"),
                                                  high=("records_per_s", "max"), acc=("accuracy", "median"),
                                                  runs=("trial", "count"))
table("2,000,000 Hyperplane records, micro-batch 500,000",
      [["Run", "Median records/s", "Lowest", "Highest", "Accuracy (%)", "Runs"]] +
      [[f"{'One process' if e == 'one process' else 'Spark'}, {k} partition{'s' if k > 1 else ''}", f"{r.rate:,.0f}", f"{r.low:,.0f}", f"{r.high:,.0f}", pc(r.acc), int(r.runs)]
       for (e, k), r in g.iterrows()], [2.0, 1.2, 0.85, 0.85, 0.9, 0.5])
figure("mixture_speed", "Speed of the mixture (median of 3 runs; bars show the range)")
rows = [["Run", "Earlier session: median records/s", "times one process", "Latest session: median records/s", "times one process"]]
m1, m2 = earlier.groupby(["engine", "partitions"]).records_per_s.median(), g.rate
for key, label in [(("one process", 1), "Mixture, one process")] + [(("spark", k), f"Mixture, Spark {k}") for k in (1, 2, 4, 8, 16)]:
    rows.append([label, f"{m1[key]:,.0f}", f"{m1[key] / m1[('one process', 1)]:.2f}",
                 f"{m2[key]:,.0f}", f"{m2[key] / m2[('one process', 1)]:.2f}"])
table("The speed test in two separate sessions", rows, [1.7, 1.3, 1.0, 1.4, 1.0])
T(f"With the same model and code, Spark on 4 to 16 partitions was {lo_now:.1f} to {hi_now:.1f} times faster than one "
  f"process in the latest session (the table and figure above), and {lo_before:.1f} to {hi_before:.1f} times in the "
  "earlier one. Spark with 1 partition is slower than one process because of its overhead. Absolute speeds change a "
  "lot between runs on this laptop, and the fastest partition count was not the same in both sessions, so only the "
  "general direction should be trusted.")
ref = alone.records_per_s
T(f"SCDA-III alone in one NumPy process, with data already in memory, did {ref.median():,.0f} records/s in the latest "
  f"session (median of {len(alone)} runs, range {ref.min():,.0f} to {ref.max():,.0f}). The mixture on Spark was "
  f"{g.rate[('spark', 4)] / ref.median():.2f}, {g.rate[('spark', 8)] / ref.median():.2f} and "
  f"{g.rate[('spark', 16)] / ref.median():.2f} times that on 4, 8 and 16 partitions. This is not a consistent lead. "
  f"Both have nearly the same accuracy on this stream ({pc(g.acc[('spark', 4)])}% and {pc(alone.accuracy.median())}%), "
  "so higher accuracy and higher speed were not shown on the same data.")

H2("6.9 Splitting the learners instead of the data")
table("Accuracy (%) on the last 90% of each stream",
      [["Stream", "SCDA-III", "Data split, 8 partitions", "Learners split, 3 widths", "Learners split, 12 widths"]] +
      [[NICE[n], pc(split.paper_scda3[n]), pc(fa.mixture_K8[n]), pc(split.panel_3_widths[n]), pc(split.panel_12_widths[n])] for n in NAMES],
      [1.3, 1.0, 1.35, 1.35, 1.35])
figure("split_accuracy", "SCDA-III, data split and learner split")
table("Synthetic streams with five unused seeds each: mean accuracy (%) and streams on which SCDA-III is beaten",
      [["Stream", "SCDA-III", "Data split, 8 partitions", "Learners split, 3 widths", "Learners split, 12 widths"]] +
      [[NICE[n], f"{100 * fmean.paper_scda3[n]:.2f}"] +
       [f"{100 * fmean[k][n]:.2f} ({wins[n, k]} of 5)" for k in ("data_split_8", "learner_split_3", "learner_split_12")]
       for n in ("sea", "hyperplane")], [1.3, 1.0, 1.35, 1.35, 1.35])
figure("split_fresh", "Five unused seeds of each synthetic stream")
T("The gain over SCDA-III is large on Airlines, about 2 points on Electricity and under 1 point on the synthetic "
  "streams, which have no label noise. It comes from the panel of learners and the extra columns, not from SCDA. "
  "Using 12 widths instead of 3 changed accuracy very little.")
table("Speed on 2,000,000 Hyperplane records, micro-batch 500,000: median of 3 trials in each of two sessions (thousand records/s)",
      [["Panel", "First: one process", "First: Spark", "Second: one process", "Second: Spark", "Spark faster by, all 6 trials"]] +
      [[w, f"{rate1[w, 'one process'] / 1000:.0f}", f"{rate1[w, 'spark'] / 1000:.0f}", f"{rate[w, 'one process'] / 1000:.0f}",
        f"{rate[w, 'spark'] / 1000:.0f}", over(w) + " times"] for w in ("3 widths", "12 widths")],
      [1.0, 1.0, 0.8, 1.1, 0.9, 1.6])
figure("split_speed", "Speed with the learners split, second session (bars show the range)")
T(f"Accuracy on this stream was {pc(ssp[ssp.panel == '3 widths'].accuracy.median())}% with 3 widths and "
  f"{pc(ssp[ssp.panel == '12 widths'].accuracy.median())}% with 12, the same in one process and on Spark. The heavier "
  "panel gains more from Spark. The laptop was slower and busier in the second session, so absolute speeds and "
  "speed-up factors differ a lot between sessions.")
T(f"In the second session SCDA-III alone in one process did {salone.median() / 1000:.0f} thousand records/s (range "
  f"{salone.min() / 1000:.0f} to {salone.max() / 1000:.0f}). The 12-width panel on Spark was slower than that. The "
  "3-width panel on Spark was faster by the medians in this session, but other sessions did not show a consistent "
  "lead, so none is claimed. These timings are not comparable with the data-split speed test, which used Structured "
  "Streaming with checkpoints.")

H2("6.10 Summary of findings")
table("What was and was not shown", [["Question", "Answer"],
      ["Can SCDA run on Spark without losing accuracy?", "Nearly, with time slices and averaging, up to 8 partitions."],
      ["Does a guaranteed merge help?", "No. It lowers accuracy badly."],
      ["Does partitioning speed up SCDA?", "Not meaningfully at these data sizes."],
      ["Does disagreement detect drift better?", "No. The error rate is better."],
      ["Is the mixture more accurate?", "Clearly on Airlines, slightly on Electricity, not on synthetic data at 8 partitions."],
      ["Is it faster than one process?", f"Than the same model, yes on a long stream ({lo_now:.1f} to {hi_before:.1f} times over two sessions). Than SCDA alone, not consistently."],
      ["Is the gain due to SCDA?", "No."],
      ["Does splitting learners keep one-process accuracy?", "Yes, up to rare rounding ties."],
      ["Does splitting learners speed things up?", f"Against the same panel: {over('3 widths')} times (3 widths), {over('12 widths')} times (12 widths). Not against SCDA alone."]], [3.0, 3.4])

# ------------------------------------------------------------------ 7
H1("7. Limitations")
bullets("All tests ran on one laptop in Spark local mode, not on a multi-node cluster.",
        "Spark does not speed up SCDA itself at these data sizes.",
        "The mixture assumes each true label arrives before the next record in the same partition. With labels delayed by a whole batch, its accuracy figures do not hold.",
        "Which experts and columns to use was decided after looking at these streams, so real-data results are somewhat optimistic.",
        "Features are scaled with the whole stream's range.",
        "No comparison was made with standard stream learners such as Hoeffding Tree, or with plain Python multiprocessing.",
        "Event-time watermarks are not implemented; the replayed data has no event times.",
        "Crash recovery was tested for distributed SCDA, not for the mixture.",
        "Per-partition drift detection was not built; the drift alarm runs on the driver.",
        "The learner-split version is a prototype without Structured Streaming or checkpoints.",
        "The synthetic streams have no label noise, and the gains on them are small.",
        "Throughput figures vary between runs. The speed test stopped unexpectedly on a 5,000,000-record stream on this machine; the cause was not confirmed.")

# ------------------------------------------------------------------ 8
H1("8. Conclusion")
T("We reproduced SCDA and ran it on Spark Structured Streaming with partition-local models merged at every "
  "micro-batch. Dividing the stream into time slices and averaging keeps accuracy close to a single learner up to "
  "8 partitions, while a merge rule that guarantees enclosure damages drift adaptation. Partitioning did not speed "
  "up SCDA. A weighted mixture of simple online learners was clearly more accurate on Airlines and slightly on "
  f"Electricity. On a long stream it ran {lo_now:.1f} to {hi_before:.1f} times faster on Spark than the same model in one "
  "process over two test sessions, but not consistently faster than SCDA alone. Splitting the learners instead of "
  f"the data kept one-process predictions and, for 12 widths, ran {over('12 widths')} times faster than one process. "
  "Both extensions are improvements built from known techniques, not new algorithms.")
H2("8.1 Future work")
bullets("Run on a multi-node cluster.", "Handle labels that arrive late.",
        "Compare with standard stream learners.", "Find a guaranteed merge rule that keeps the ball small enough to learn.")

# ------------------------------------------------------------------ 9
H1("9. GitHub repository (committed version)")
table("Repository (private)", [["Item", "Detail"],
      ["Repository link", "https://github.com/Prajesh0007/Big-Data-BD39"], ["Branch", "main"],
      ["Commit with code and results", commit]], [2.0, 4.4])
T("Result tables are in results/tables, charts in results/figures, the values behind them in results/values, and the output of the runs in results/logs.")

d.add_page_break()  # keep the reference list together
H1("References")
assert len(cited) == len(SOURCES), sorted(set(SOURCES) - set(cited))  # every entry is cited in the text
for n, key in enumerate(cited, 1):
    p = d.add_paragraph(f"[{n}]\t{SOURCES[key]}")
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.45), Inches(-0.45)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
    p.paragraph_format.line_spacing = 1.25

Path(out).parent.mkdir(exist_ok=True)
d.save(out)
try:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    try:
        doc = word.Documents.Open(str(Path(out).resolve()))
        for style, before in ((-20, 8), (-21, 0)):  # Word's own TOC 1 and TOC 2 styles
            fmt = doc.Styles(style).ParagraphFormat
            fmt.SpaceBefore, fmt.SpaceAfter, fmt.LineSpacingRule = before, 4, 1  # 1 = one and a half lines
        doc.TablesOfContents(1).Update()
        doc.Save()
        doc.Close()
    finally:
        word.Quit()
except ImportError:
    print("Microsoft Word not available: open the file and press F9 on the table of contents")
print("saved", out, count)
