"""Registered S3 response equations, driven by fixed fields and independent role seeds."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
LAWS = (1100, 1105, 113, 129, 213)
ROLES = ("F1", "F2", "K1", "K2", "K3", "K4", "test")
CELLS = ["panel", "S", "phi", "kappa_center", "world"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def load_inputs():
    path = HERE / "generator_inputs.npz"
    meta = read(HERE / "generator_inputs_lock.json")
    assert sha(path) == meta["arrays_sha256"]
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, meta


def draw_kappa(seed, panel, offset_scale, phi, center, world):
    # A single world-level reliability is shared by all seven independently perturbed campaigns.
    panel_code = {"multitrack": 1, "singletrack": 2}[panel]
    sequence = np.random.SeedSequence([int(seed), panel_code, int(offset_scale), int(phi),
                                       int(2 * center), int(world)])
    return float(np.random.default_rng(sequence).uniform(center - .2, center + .2))


@dataclass
class Response:
    matched: np.ndarray
    shifted: np.ndarray
    offset_component: np.ndarray
    residual: np.ndarray
    beta: float
    empirical_source: str


def draw_campaign(row, kappa, physical, inputs, spec):
    rng = np.random.default_rng(int(row.seed))
    uniform = float(rng.uniform(-1., 1.))
    if row.panel == "singletrack":
        reference = inputs["single_reference_um"]
        if physical.shape != reference.shape:
            raise ValueError("A single-track role requires its registered process locations")
        mixed = reference + kappa * (physical - reference)
        beta = uniform * row.S * spec["single_fractional_offset_unit"]
        offset = beta * mixed
        origin = str(rng.choice(spec["single_F_campaigns"]))
        pool = inputs["single_F_residual_um"][inputs["single_F_campaign"] == origin]
        residual = rng.choice(pool, size=reference.shape, replace=True)
        fixed = mixed + row.phi * inputs["single_structure_um"] + residual
    elif row.panel == "multitrack":
        block = inputs["multitrack_block"] == int(row.geometry_block)
        reference = inputs["multitrack_reference_um"][block]
        if physical.shape != reference.shape or reference.shape != (4, 3, 45):
            raise ValueError("A multitrack role requires four programs with three sections and 45 tracks")
        mixed = reference + kappa * (physical - reference)
        beta = uniform * row.S * spec["multi_offset_unit_um"]
        offset = np.full_like(reference, beta)
        origin = str(rng.choice(sorted(spec["multi_circular_track_block_lengths"])))
        template = inputs["residual_" + origin]
        length = spec["multi_circular_track_block_lengths"][origin]
        starts = rng.integers(template.shape[1], size=(len(reference), int(np.ceil(45 / length))))
        indices = (starts[:, :, None] + np.arange(length)) % template.shape[1]
        indices = indices.reshape(len(reference), -1)[:, :45]
        residual = template[:, indices].transpose(1, 0, 2)
        fixed = mixed + spec["multi_mean_offset_um"] + row.phi * inputs["multitrack_structure_um"][block] + residual
    else:
        raise ValueError(f"Unknown simulation panel: {row.panel}")
    if not np.isfinite(fixed).all():
        raise ValueError("Nonfinite synthetic response")
    matched = fixed + offset
    shifted = fixed + 2. * offset if row.role == "test" else matched.copy()
    return Response(matched, shifted, offset, residual, beta, origin)


def catalog_single(folder):
    design_path = HERE / "single_field_bank/single_field_bank_design.json"
    record_path = folder / "field_manifest.json"
    m = read(record_path)
    assert m["stage"] == "S3b_input_thermal_fields" and m["device"] == "NVIDIA H200 NVL"
    assert m["design_sha256"] == sha(design_path) and (m["conditions"], m["source_calls"]) == (36, 72)
    assert datetime.fromisoformat(m["start_utc"]) >= datetime.fromisoformat(read(design_path)["earliest_start"])
    assert set(m["files"]) == {"generic_fields.csv", "generic_fields.receipt.json"}
    for name, h in m["files"].items():
        assert sha(folder / name) == h, name
    original = read(folder / "generic_fields.receipt.json")
    assert original["field_sha256"] == m["files"]["generic_fields.csv"]
    lookup = pd.read_csv(folder / "generic_fields.csv").set_index("condition_id", verify_integrity=True)
    order = pd.read_csv(HERE / "generic_single_track_grid.csv").condition
    assert set(lookup.index) == set(order)
    ordered = lookup.loc[order]
    fields = ordered[["sim_1100", "sim_1105"]].to_numpy(float)
    assert np.isfinite(fields).all() and np.all(fields >= 0)
    calls = pd.DataFrame(original["calls"]).set_index(["condition", "source"], verify_integrity=True)
    assert len(calls) == 72 and calls.device.eq("NVIDIA H200 NVL").all()
    seconds = np.column_stack([calls.loc[[(c, law) for c in order], "seconds"].to_numpy() for law in LAWS[:2]])
    assert np.isfinite(seconds).all() and (seconds > 0).all()
    return fields, seconds


def catalog_multi(folder):
    design_path = STUDY / "development/multitrack_bank/bank_design.json"
    design = read(design_path)
    manifest = read(folder / "field_manifest.json")
    stamp = manifest["stamp"]
    assert stamp["stage"] == "s3a" and stamp["design"] == sha(design_path)
    assert stamp["worker"] == design["worker_sha256"] and stamp["runtime"] == design["runtime_sha256"]
    assert manifest["blocks"] == 288 and manifest["gpu"] == "NVIDIA H200 NVL"
    assert tuple(design["s3_laws"]) == LAWS
    dim = (len(design["s3_programs"]), len(design["wind"]), len(design["histories"]),
           len(design["attenuation"]), len(LAWS), 3, 45)
    data = np.empty(dim, dtype=np.float64)
    expected_files = set()
    for i, program in enumerate(design["s3_programs"]):
        for wi, wind in enumerate(design["wind"]):
            for hi, history in enumerate(design["histories"]):
                p = folder / f"{program[0]}_w{wi}_{history}.npz"
                r = p.with_suffix(".json")
                assert sha(p) == manifest["files"][p.name] and sha(r) == manifest["files"][r.name]
                expected_files.update((p.name, r.name))
                info = read(r)
                assert info["stamp"] == stamp and info["gpu"] == manifest["gpu"] and info["program"] == program
                assert info["wind_m_s"] == wind and info["history"] == history and info["output_sha256"] == manifest["files"][p.name]
                assert datetime.fromisoformat(info["start_utc"]) >= datetime.fromisoformat(design["s3_field_start"])
                with np.load(p, allow_pickle=False) as z:
                    assert z["depth_um"].shape == (3, 45, 15)
                    np.testing.assert_array_equal(z["track"], np.arange(1, 46))
                    np.testing.assert_allclose(z["section_mm"], np.array(design["section_fractions"]) * program[1])
                    for ai, atten in enumerate(design["attenuation"]):
                        for li, law in enumerate(LAWS):
                            col = np.flatnonzero((z["source_id"] == law) & (z["attenuation"] == atten)).item()
                            data[i, wi, hi, ai, li] = z["depth_um"][:, :, col]
    assert expected_files == set(manifest["files"])
    assert np.isfinite(data).all() and np.all(data > 0)
    return data, [p[0] for p in design["s3_programs"]]


def physical_for_role(row, catalog, inputs):
    if row.panel == "singletrack":
        return catalog[:, LAWS.index(int(row.source_id))]
    return catalog[inputs["multitrack_block"] == int(row.geometry_block), int(row.wind_index),
                   int(row.optical_history_index), int(row.attenuation_index), LAWS.index(int(row.source_id))]


def load_worlds(panel):
    source = HERE / "world_design.csv.gz"
    spec = read(HERE / "world_design_lock.json")
    if sha(source) != spec["compressed_design_sha256"]:
        raise ValueError("Issued design no longer matches its lock")
    frame = pd.read_csv(source)
    matched = frame[(frame.panel == panel) & (frame.scenario == "exchangeable")]
    if len(matched) != 12600:
        raise ValueError("A panel must contain 1,800 seven-role worlds")
    return matched
