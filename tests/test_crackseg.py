import numpy as np
import pytest

from crackseg import METHODS, PipelineConfig, measure_cracks, run_pipeline, segmentation_metrics
from crackseg.io import imread, imwrite, load_mask
from crackseg.postprocess import bridge_gaps, filter_objects
from crackseg.synthetic import make_crack_image


def test_measure_straight_line():
    m = np.zeros((50, 120), bool)
    m[20:23, 10:110] = True  # 100 px długości, 3 px szerokości
    df, summ, _ = measure_cracks(m, mm_per_px=0.5)
    assert len(df) == 1
    assert summ["total_length_px"] == pytest.approx(97, abs=4)  # szkielet krótszy o ~szerokość
    assert summ["mean_width_px"] == pytest.approx(3, abs=0.3)
    assert summ["total_length_mm"] == pytest.approx(summ["total_length_px"] * 0.5)


def test_measure_diagonal_length():
    m = np.eye(80, dtype=bool)
    _, summ, _ = measure_cracks(m)
    assert summ["total_length_px"] == pytest.approx(79 * np.sqrt(2), rel=0.02)


def test_metrics_tolerance():
    gt = np.zeros((40, 40), bool)
    gt[20, 5:35] = True
    pred = np.roll(gt, 2, axis=0)  # przesunięcie o 2 px – w granicy tolerancji
    m = segmentation_metrics(pred, gt, tol=2)
    assert m["precision"] == 1 and m["recall"] == 1 and m["iou"] == 0
    m = segmentation_metrics(np.roll(gt, 3, axis=0), gt, tol=2)
    assert m["f1"] == 0


def test_metrics_empty_gt():
    gt = np.zeros((10, 10), bool)
    assert segmentation_metrics(gt, gt)["f1"] == 1
    pred = gt.copy(); pred[5, 5] = True
    m = segmentation_metrics(pred, gt)
    assert m["precision"] == 0 and np.isnan(m["recall"])


def test_filter_removes_blob_keeps_line():
    m = np.zeros((100, 100), bool)
    m[10:13, 10:90] = True           # pęknięcie
    yy, xx = np.mgrid[:100, :100]
    m |= (yy - 60) ** 2 + (xx - 50) ** 2 < 100  # plama
    out = filter_objects(m)
    assert out[11, 50] and not out[60, 50]


def test_bridge_gaps():
    m = np.zeros((20, 100), bool)
    m[10, 5:45] = True
    m[10, 49:95] = True
    out = bridge_gaps(m, max_gap=5)
    assert out[10, 47]


@pytest.mark.parametrize("method", list(METHODS))
def test_methods_run(method):
    img, gt = make_crack_image(seed=3, difficulty="easy")
    res = run_pipeline(img, PipelineConfig(method=method))
    assert res.mask.shape == gt.shape and res.mask.dtype == bool


@pytest.mark.parametrize("method", ["frangi", "blackhat", "sauvola"])
def test_methods_quality_easy(method):
    img, gt = make_crack_image(seed=3, difficulty="easy")
    res = run_pipeline(img, PipelineConfig(method=method))
    assert segmentation_metrics(res.mask, gt)["f1"] > 0.8


def test_unicode_path_io(tmp_path):
    p = tmp_path / "ObrazÓż" / "maska.png"
    m = np.zeros((10, 10), bool); m[2:4] = True
    imwrite(p, m)
    assert imread(p).shape == (10, 10, 3)
    assert (load_mask(p) == m).all()


def test_config_with_param():
    cfg = PipelineConfig().with_param("preproc.clahe_clip", 3.0).with_param("method_params.sigmas", (1, 2))
    assert cfg.preproc.clahe_clip == 3.0 and cfg.method_params["sigmas"] == (1, 2)
    assert PipelineConfig().preproc.clahe_clip == 2.0


def test_mask_transform_and_no_stretch(tmp_path):
    m = np.zeros((20, 40), bool); m[2, :10] = True
    p = tmp_path / "m.png"; imwrite(p, m)
    assert load_mask(p, (20, 40), "rot180")[17, 35]
    assert load_mask(p, (40, 20), "rot90").shape == (40, 20)
    with pytest.raises(ValueError):
        load_mask(p, (40, 20))  # inna orientacja -> błąd zamiast rozciągania
    assert load_mask(p, (10, 20)).shape == (10, 20)  # te same proporcje -> skalowanie dozwolone


@pytest.mark.parametrize("method", ["linear_blackhat", "fusion"])
def test_extra_methods(method):
    img, gt = make_crack_image(seed=3, difficulty="easy")
    res = run_pipeline(img, PipelineConfig(method=method))
    assert segmentation_metrics(res.mask, gt)["f1"] > 0.6


def test_object_rule_removes_weak_objects():
    from crackseg.objects import object_features, apply_rule, keep_objects
    gray = np.full((80, 120), 200, np.uint8)
    resp = np.zeros((80, 120), np.float32)
    m = np.zeros((80, 120), bool)
    m[20:23, 10:110] = True; resp[20:23, 10:110] = 0.95   # silny obiekt
    m[60:62, 10:80] = True; resp[60:62, 10:80] = 0.4      # słaby obiekt
    gray[m] = 80
    labels, feats = object_features(m, gray, resp)
    assert len(feats) == 2
    out = keep_objects(labels, apply_rule(feats, {"resp_mean": 0.8}))
    assert out[21, 50] and not out[61, 50]
    cfg = PipelineConfig(method="blackhat", object_filter="rule", object_rule={"resp_mean": 0.5})
    img, _ = make_crack_image(seed=3, difficulty="easy")
    assert run_pipeline(img, cfg).mask.dtype == bool
