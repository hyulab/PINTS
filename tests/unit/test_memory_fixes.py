"""The memory fixes keep the output: lean `sort_lines`, block-wise `peak_bed_to_gtf`, window-test results returned
as frames, and per-chromosome frames released after concatenation."""
import gzip
import pickle
import random

import numpy as np
import pandas as pd
import pytest

from pints import bed_ops
from pints import calling_engine as ce
from pints import io_engine


def _reference_sort(lines, start_column=None):
    """`sort_lines` as it was: every record split into its fields first."""
    rows = bed_ops._fields(lines)
    if start_column is None and rows:
        start_column = bed_ops._start_column(rows[0])
    by_chrom = {}
    for i, r in enumerate(rows):
        by_chrom.setdefault(r[0], []).append(i)
    out = []
    for chrom in sorted(by_chrom, key=lambda c: c.encode()):
        members = by_chrom[chrom]
        starts = np.fromiter((int(rows[i][start_column - 1]) for i in members), dtype=np.int64, count=len(members))
        if np.unique(starts).shape[0] == starts.shape[0]:
            order = np.argsort(starts, kind="stable").tolist()
        else:
            order = bed_ops._std_sort(list(range(len(members))), starts.tolist())
        out.extend(lines[members[j]] for j in order)
    return out


def _random_records(rng, n, gtf):
    lines = []
    for i in range(n):
        c = rng.choice(["chr1", "chr10", "chr2", "chrX", "chrUn_gl000220"])
        st = rng.randint(0, rng.choice([5, 50, 10 ** 6]))
        en = st + rng.randint(0, 20)
        if gtf:
            lines.append("%s\tPINTS\tpeak\t%d\t%d\t0.1\t+\t0\tpeak_name p%d;\n" % (c, st, en, i))
        else:
            lines.append("%s\t%d\t%d\tp%d\t%r\t%s\n" % (c, st, en, i, rng.random(), rng.choice("+-")))
    return lines


@pytest.mark.parametrize("gtf", [False, True])
def test_sort_lines_matches_full_split(gtf):
    rng = random.Random(20261127)
    for n in (0, 1, 5, 17, 40, 200, 3000):  # below, at and above the insertion-sort threshold, with many ties
        for _ in range(10):
            lines = _random_records(rng, n, gtf)
            assert bed_ops.sort_lines(list(lines)) == _reference_sort(list(lines))
            if lines:
                sc = 4 if gtf else 2
                assert bed_ops.sort_lines(list(lines), sc) == _reference_sort(list(lines), sc)


@pytest.mark.parametrize("bad", [["chr1\t5\n"], ["chr1\t5\t9\n", "chr1\tx\t9\n"], ["chr1\t5\t9\n", "chr2\n"]])
def test_sort_lines_rejects_what_it_rejected(bad):
    with pytest.raises(ValueError):
        _reference_sort(bad)
    with pytest.raises(ValueError):
        bed_ops.sort_lines(bad)


def _peak_frame(rng, n, strand):
    if n == 0:  # an empty table with the column types of a real one
        return _peak_frame(rng, 3, strand).iloc[:0].copy()
    df = pd.DataFrame({
        "chromosome": [rng.choice(["chr1", "chr2", "chr10"]) for _ in range(n)],
        "start": [rng.randint(0, 300) for _ in range(n)],
        "name": ["p%s%d" % (strand, i) for i in range(n)],
        "pval": [rng.random() for _ in range(n)],
        "strand": strand,
        "reads": [rng.randint(1, 50) for _ in range(n)],
        "mu_0": [rng.random() for _ in range(n)], "pi_0": [rng.random() for _ in range(n)],
        "mu_1": [rng.random() * 5 for _ in range(n)], "pi_1": [rng.random() for _ in range(n)],
        "var_1": [rng.random() for _ in range(n)],
        "summit": [rng.randint(0, 300) for _ in range(n)], "summit_val": [rng.randint(1, 9) for _ in range(n)],
        "ler_1": [rng.randint(0, 3) for _ in range(n)], "ler_2": [rng.randint(0, 3) for _ in range(n)],
        "ler_3": [rng.randint(0, 3) for _ in range(n)], "non_zeros": [rng.randint(1, 9) for _ in range(n)],
    })
    df["end"] = df["start"] + [rng.randint(1, 30) for _ in range(n)]
    df["padj"] = df["pval"] * 1.5
    return df


def _reference_gtf(pl_df, mn_df, save_to, version=""):
    """`peak_bed_to_gtf` as it was (whole-table attribute strings, sorted with them)."""
    result = pd.concat([pl_df, mn_df])
    result["attribute"] = "peak_name " + result["name"] + "; reads " + result["reads"].map(str) + "; pval " + \
        result["pval"].map(str) + "; qval " + result["padj"].map(str) + "; mu_bg " + result["mu_0"].map(str) + \
        "; pi_bg " + result["pi_0"].map(str) + "; mu_peak " + result["mu_1"].map(str) + "; pi_peak " + \
        result["pi_1"].map(str) + "; ler1 " + result["ler_1"].map(str) + "; ler2 " + result["ler_2"].map(str) + \
        "; ler3 " + result["ler_3"].map(str) + "; summit " + result["summit"].map(str)
    result["source"] = "PINTS_ver{ver}".format(ver=version)
    result["feature"] = "peak"
    result["frame"] = 0
    result["start"] += 1
    result = result.sort_values(by=["chromosome", "start"])
    result.loc[:, ("chromosome", "source", "feature", "start", "end", "padj", "strand", "frame",
                   "attribute")].to_csv(save_to, sep="\t", index=False, header=False)
    io_engine.index_bed_file(save_to)


# test names must not contain "bed": index_bed_file picks the tabix preset by searching the whole path for "bed"
@pytest.mark.parametrize("n_pl,n_mn,block", [(0, 0, 4), (0, 7, 4), (500, 400, 1 << 20), (500, 400, 64), (500, 400, 1)])
def test_gtf_writer_blocks_match_whole_table(tmp_path, monkeypatch, n_pl, n_mn, block):
    rng = random.Random(n_pl * 1000 + n_mn + block)
    pl, mn = _peak_frame(rng, n_pl, "+"), _peak_frame(rng, n_mn, "-")
    pl_before, mn_before = pl.copy(), mn.copy()
    _reference_gtf(pl.copy(), mn.copy(), str(tmp_path / "ref.gtf"), version="9.9")
    monkeypatch.setattr(io_engine, "_GTF_BLOCK_ROWS", block)
    io_engine.peak_bed_to_gtf(pl, mn, str(tmp_path / "new.gtf"), version="9.9")
    with gzip.open(tmp_path / "ref.gtf.gz", "rb") as a, gzip.open(tmp_path / "new.gtf.gz", "rb") as b:
        assert a.read() == b.read()
    pd.testing.assert_frame_equal(pl, pl_before)  # the callers' tables are left as they were
    pd.testing.assert_frame_equal(mn, mn_before)


def _odd_strands(rng, n_pl, n_mn):
    """Strand tables whose columns concatenate to other dtypes (int and float, all-NA, object), with shuffled,
    overlapping index labels and many tied starts."""
    pl, mn = _peak_frame(rng, n_pl, "+"), _peak_frame(rng, n_mn, "-")
    if n_mn:
        mn["reads"] = mn["reads"].astype(float)  # int + float -> float64: pl's reads print as 3.0
        mn["ler_1"] = np.nan  # all-NA float + int
        mn["summit"] = mn["summit"].astype(object)
        mn["start"] = mn["start"] // 50  # ties within and across strands
    if n_pl:
        pl["pval"] = pl["pval"].astype(object)
        pl.loc[pl.index[0], "padj"] = np.nan
        pl["start"] = pl["start"] // 50
        pl.index = rng.sample(range(n_pl + n_mn), n_pl)
    if n_mn:
        mn.index = rng.sample(range(n_pl + n_mn), n_mn)
    return pl, mn


@pytest.mark.parametrize("n_pl,n_mn,block", [(300, 0, 7), (0, 300, 7), (300, 200, 1 << 20), (300, 200, 16),
                                             (1, 1, 1), (300, 200, 1)])
def test_gtf_writer_dtypes_ties_and_labels(tmp_path, monkeypatch, n_pl, n_mn, block):
    rng = random.Random(7 * n_pl + n_mn + block)
    pl, mn = _odd_strands(rng, n_pl, n_mn)
    pl_before, mn_before = pl.copy(), mn.copy()
    _reference_gtf(pl.copy(), mn.copy(), str(tmp_path / "ref.gtf"), version="9.9")
    monkeypatch.setattr(io_engine, "_GTF_BLOCK_ROWS", block)
    io_engine.peak_bed_to_gtf(pl, mn, str(tmp_path / "new.gtf"), version="9.9")
    for ext in (".gz", ".gz.csi"):
        assert (tmp_path / ("ref.gtf" + ext)).read_bytes() == (tmp_path / ("new.gtf" + ext)).read_bytes()
    pd.testing.assert_frame_equal(pl, pl_before)
    pd.testing.assert_frame_equal(mn, mn_before)



SPECIAL = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1e-300, 5e-324, 1e22, 1e16, 0.1 + 0.2, 1 / 3, 123456789.125]


@pytest.mark.parametrize("n_pl,n_mn,block,threads,task_blocks,strings",
                         [(300, 200, 1 << 20, 1, 64, "object"), (300, 200, 16, 3, 1, "object"),
                          (300, 0, 7, 2, 1, "str"), (0, 300, 1, 1, 2, "str"), (2000, 1500, 333, 4, 1, "str"),
                          (0, 0, 4, 3, 1, "object")])
def test_gtf_writer_fast_lines(tmp_path, monkeypatch, n_pl, n_mn, block, threads, task_blocks, strings):
    """Plain dtypes take the direct line formatting: same file and index as the whole-table writer, with missing
    scores, special floats and large integers, any block size, compressed in threads."""
    rng = random.Random(n_pl + 3 * n_mn + block)
    pl, mn = _peak_frame(rng, n_pl, "+"), _peak_frame(rng, n_mn, "-")
    for df in (pl, mn):
        if df.shape[0]:
            for c in ("padj", "pval", "mu_0", "pi_1"):
                df.loc[df.index[::7], c] = [rng.choice(SPECIAL) for _ in range(len(df.index[::7]))]
            df.loc[df.index[::5], "reads"] = 2 ** 62 + 1
            df["start"] = df["start"] // 20
        for c in ("chromosome", "strand", "name"):
            df[c] = df[c].astype(strings)
    pl_before, mn_before = pl.copy(), mn.copy()
    _reference_gtf(pl.copy(), mn.copy(), str(tmp_path / "ref.gtf"), version="9.9")
    calls = []
    fast = io_engine._gtf_text_fast
    monkeypatch.setattr(io_engine, "_gtf_text_fast", lambda *a: calls.append(1) or fast(*a))
    monkeypatch.setattr(io_engine, "_GTF_BLOCK_ROWS", block)
    monkeypatch.setattr(io_engine, "_BGZF_TASK_BLOCKS", task_blocks)
    io_engine.peak_bed_to_gtf(pl, mn, str(tmp_path / "new.gtf"), version="9.9", threads=threads)
    assert len(calls) == -(-(n_pl + n_mn) // block)
    for ext in (".gz", ".gz.csi"):
        assert (tmp_path / ("ref.gtf" + ext)).read_bytes() == (tmp_path / ("new.gtf" + ext)).read_bytes()
    assert not (tmp_path / "new.gtf").exists()
    pd.testing.assert_frame_equal(pl, pl_before)
    pd.testing.assert_frame_equal(mn, mn_before)


@pytest.mark.parametrize("change", ["name_na", "float32", "object_number", "nullable_int"])
def test_gtf_writer_other_dtypes_keep_to_csv(tmp_path, monkeypatch, change):
    """Columns that str() would format differently from to_csv / map(str) go through the DataFrame path."""
    rng = random.Random(len(change))
    pl, mn = _peak_frame(rng, 200, "+"), _peak_frame(rng, 150, "-")
    if change == "name_na":
        pl.loc[pl.index[3], "name"] = np.nan
    elif change == "float32":
        mn["mu_1"] = mn["mu_1"].astype(np.float32)
        pl["mu_1"] = pl["mu_1"].astype(np.float32)
    elif change == "object_number":
        mn["summit"] = mn["summit"].astype(object)
    else:
        pl["reads"] = pl["reads"].astype("Int64")
        pl.loc[pl.index[2], "reads"] = pd.NA
    _reference_gtf(pl.copy(), mn.copy(), str(tmp_path / "ref.gtf"), version="9.9")
    monkeypatch.setattr(io_engine, "_gtf_text_fast", None)  # would fail if called
    io_engine.peak_bed_to_gtf(pl, mn, str(tmp_path / "new.gtf"), version="9.9", threads=2)
    for ext in (".gz", ".gz.csi"):
        assert (tmp_path / ("ref.gtf" + ext)).read_bytes() == (tmp_path / ("new.gtf" + ext)).read_bytes()


@pytest.mark.parametrize("threads,task_blocks", [(1, 64), (3, 1), (2, 2)])
def test_write_bgzf_matches_tabix_compress(tmp_path, monkeypatch, threads, task_blocks):
    """Text in pieces of any size (empty, below, at and above a BGZF block, multi-byte characters) gives the
    bytes pysam.tabix_compress writes for the whole text."""
    import pysam
    monkeypatch.setattr(io_engine, "_BGZF_TASK_BLOCKS", task_blocks)
    rng = random.Random(threads * 10 + task_blocks)
    B = io_engine._BGZF_BLOCK
    alphabet = "ACGT\t\n;é"
    for sizes in ([], [0], [1], [B - 1], [B], [B + 1], [0, B - 1, 1, 0, 2], [3 * B + 5, 7, B - 7, 5 * B],
                  [rng.randint(0, 3 * B) for _ in range(12)], [rng.randint(0, 300) for _ in range(500)]):
        texts = ["".join(rng.choice(alphabet) for _ in range(n)) for n in sizes]
        (tmp_path / "plain.txt").write_text("".join(texts), encoding="utf-8")
        pysam.tabix_compress(str(tmp_path / "plain.txt"), str(tmp_path / "ref.gz"), force=True)
        with open(tmp_path / "new.gz", "wb") as fh:
            io_engine._write_bgzf(fh, iter(texts), threads)
        assert (tmp_path / "ref.gz").read_bytes() == (tmp_path / "new.gz").read_bytes(), sizes

ROW = ("chr1", 100, 105, "p1", 0.01, 7, 0.5, 0.1, 2.0, 0.2, 1.5, 102, 3, 1, 0, 1, 5)


def _rows(rng, n):
    out = []
    for i in range(n):
        r = list(ROW)
        r[1] = rng.randint(0, 10 ** 6)
        r[2] = r[1] + rng.randint(1, 50)
        r[3] = "chr1-%d" % i
        r[4], r[6], r[7], r[8], r[9], r[10] = (rng.random() for _ in range(6))
        if i % 7 == 0:  # check_window's early return: 1., 0., 0. and integer LER counts
            r[4], r[6], r[7], r[13], r[14], r[15] = 1., 0., 0., 0, 0, 0
        if i % 2:  # numpy scalars, as the statistics return them
            r = [np.float64(v) if isinstance(v, float) else v for v in r]
        out.append(tuple(r))
    return out


@pytest.mark.parametrize("sign", ["+", "-"])
def test_chunk_frames_equal_whole_list_frame(sign):
    rng = random.Random(7)
    for n in (0, 1, 50, 3000):
        rows = _rows(rng, n)
        for k in (0, 1, 5, 12):
            cuts = sorted(rng.randint(0, n) for _ in range(k))
            parts, a = [], 0
            for c in cuts + [n]:
                parts.append(rows[a:c])
                a = c
            parts = [[]] + parts + [[]]
            frames = [pickle.loads(pickle.dumps(ce._bins_to_df(p, sign))) for p in parts]
            whole = ce._bins_to_df(rows, sign)
            got = ce._concat_unit_frames(frames, sign)
            pd.testing.assert_frame_equal(got, whole, check_exact=True)
            assert list(got.dtypes) == list(whole.dtypes)


@pytest.mark.parametrize("gtf", [False, True])
def test_sort_order_codes_matches_sort_lines(gtf):
    """The row order computed without the lines is the order sort_lines gives the lines (ties included)."""
    rng = random.Random(4242)
    sc = 4 if gtf else 2
    for n in (0, 1, 5, 17, 40, 200, 3000):
        for _ in range(10):
            lines = _random_records(rng, n, gtf)
            fields = [ln.split("\t") for ln in lines]
            names = sorted({f[0] for f in fields}, key=lambda c: rng.random())  # codes in no particular order
            code_of = {c: k for k, c in enumerate(names)}
            order = bed_ops.sort_order_codes([code_of[f[0]] for f in fields], names, [int(f[sc - 1]) for f in fields])
            assert [lines[i] for i in order] == bed_ops.sort_lines(list(lines))


def test_presorted_index_equals_sorting_index(tmp_path):
    rng = random.Random(99)
    lines = _random_records(rng, 2000, True)
    # (sort_lines is not idempotent: re-sorting sorted records can reorder ties, so a file is sorted exactly once)
    for name, content in (("a", lines), ("b", bed_ops.sort_lines(list(lines)))):
        with open(tmp_path / (name + ".gtf"), "w") as fh:
            fh.writelines(content)
    io_engine.index_bed_file(str(tmp_path / "a.gtf"))
    io_engine.index_bed_file(str(tmp_path / "b.gtf"), presorted=True)
    for ext in (".gz", ".gz.csi"):
        assert (tmp_path / ("a.gtf" + ext)).read_bytes() == (tmp_path / ("b.gtf" + ext)).read_bytes()


def _boom(x):
    raise ValueError(x)


def test_released_call_releases_heap_around_task(monkeypatch):
    calls = []
    monkeypatch.setattr(ce, "_release_free_heap", lambda: calls.append("trim"))
    assert ce._released_call(lambda a, b: calls.append("task") or a + b, (2, 3)) == 5
    assert calls == ["trim", "task", "trim"]
    calls.clear()
    with pytest.raises(ValueError):
        ce._released_call(_boom, ("x",))
    assert calls == ["trim", "trim"]


def test_apply_released_on_a_pool():
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as pool:
        assert ce._apply_released(pool, divmod, (17, 5)).get(timeout=60) == (3, 2)
        assert pool.starmap_async(ce._released_call, [(divmod, (9, 4)), (pow, (2, 5))]).get(timeout=60) == [(2, 1), 32]
        with pytest.raises(ValueError):
            ce._apply_released(pool, _boom, ("y",)).get(timeout=60)


def test_indexed_call_releases_heap_around_task(monkeypatch):
    calls = []
    monkeypatch.setattr(ce, "_release_free_heap", lambda: calls.append("trim"))
    assert ce._indexed_call(7, lambda a: calls.append("task") or a * 2, (21,)) == (7, 42)
    assert calls == ["trim", "task", "trim"]
