"""End-to-end verification harness for the CMPE464 Telco Customer Churn notebook.

Executes the public Colab notebook from top to bottom in a fresh Jupyter kernel
(mirroring Google Colab's "Restart session and run all") and audits deliverable
contracts: zero uncaught exceptions, 100% English content (zero Cyrillic),
absence of local paths or credentials, course header completeness, deterministic
cleanup, and exact stratified 70/15/15 split integrity.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import re
import sys
from pathlib import Path

import nbclient
import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "CMPE464_Telco_Customer_Churn.ipynb"

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Windows drive path", re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")),
    ("Unix user home path", re.compile(r"/(?:Users|home)/")),
    ("Desktop path reference", re.compile(r"\bDesktop[/\\]", re.IGNORECASE)),
    ("file URI", re.compile(r"file://", re.IGNORECASE)),
    ("Google Drive mount", re.compile(r"drive\.mount\s*\(")),
    ("Colab manual file upload", re.compile(r"files\.upload\s*\(")),
    ("Kaggle credentials", re.compile(r"kaggle\.json|KAGGLE_USERNAME|KAGGLE_KEY", re.IGNORECASE)),
    ("Private API key/token", re.compile(r"\b(?:API_KEY|SECRET_KEY|ghp_[A-Za-z0-9]+|sk-[A-Za-z0-9]+)\b")),
    ("Private study directory reference", re.compile(r"\bstudy_notes\b", re.IGNORECASE)),
]

ALLOWED_COLAB_IMPORTS: frozenset[str] = frozenset(
    {
        # Python standard library
        "collections",
        "math",
        "os",
        "pathlib",
        "random",
        "re",
        "sys",
        "typing",
        "warnings",
        # Preinstalled Google Colab scientific / ML stack
        "IPython",
        "keras",
        "matplotlib",
        "numpy",
        "pandas",
        "scipy",
        "seaborn",
        "sklearn",
        "tensorflow",
        "xgboost",
    }
)

SPLIT_ROW_RE = re.compile(
    r"^\s*\d+\s+(Train|Validation|Test)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s*$",
    re.MULTILINE,
)
TOTAL_CLEANED_RE = re.compile(r"Cleaned dataset rows:\s*(\d+)")
MISSING_TOTAL_CHARGES_RE = re.compile(r"Missing TotalCharges after numeric parsing:\s*(\d+)")
DUPLICATE_RECORDS_RE = re.compile(r"Exact duplicate customer records:\s*(\d+)")
ZERO_TENURE_MISSING_RE = re.compile(r"Missing TotalCharges rows with tenure == 0:\s*(\d+)\s*/\s*(\d+)")
SELECTED_FEATURES_SUMMARY_RE = re.compile(
    r"Selected features retained:\s*(\d+)\s*/\s*(\d+)\s*\(pruned\s*(\d+)\s+near-zero-signal features\)"
)
XGB_SCALE_POS_WEIGHT_RE = re.compile(r"Training scale_pos_weight:\s*([\d.]+)")
XGB_CONFIG_COUNT_RE = re.compile(r"XGBoost tuning configurations evaluated:\s*(\d+)")
XGB_BEST_VAL_AUC_RE = re.compile(r"Best XGBoost validation ROC-AUC:\s*([\d.]+)")
XGB_BEST_THRESHOLD_RE = re.compile(
    r"Best XGBoost validation threshold:\s*([\d.]+)\s*\|\s*Val F1:\s*([\d.]+)\s*\|\s*Val Precision:\s*([\d.]+)\s*\|\s*Val Recall:\s*([\d.]+)"
)
MLP_CLASS_WEIGHT_RE = re.compile(
    r"Training MLP class_weight -> No Churn \(0\):\s*([\d.]+)\s*\|\s*Churn \(1\):\s*([\d.]+)"
)
MLP_CONFIG_COUNT_RE = re.compile(r"MLP tuning configurations evaluated:\s*(\d+)")
MLP_BEST_VAL_AUC_RE = re.compile(r"Best MLP validation ROC-AUC:\s*([\d.]+)")
MLP_BEST_THRESHOLD_RE = re.compile(
    r"Best MLP validation threshold:\s*([\d.]+)\s*\|\s*Val F1:\s*([\d.]+)\s*\|\s*Val Precision:\s*([\d.]+)\s*\|\s*Val Recall:\s*([\d.]+)"
)
TEST_EVAL_RE = re.compile(
    r"Test Evaluation\s*\|\s*(XGBoost|Keras MLP)\s*\|\s*Threshold:\s*([\d.]+)\s*\|\s*"
    r"Accuracy:\s*([\d.]+)\s*\|\s*Precision:\s*([\d.]+)\s*\|\s*Recall:\s*([\d.]+)\s*\|\s*"
    r"F1:\s*([\d.]+)\s*\|\s*ROC-AUC:\s*([\d.]+)"
)
TEST_CM_RE = re.compile(
    r"(XGBoost|Keras MLP)\s+Test Confusion Matrix\s*->\s*TN:\s*(\d+)\s*\|\s*FP:\s*(\d+)\s*\|\s*FN:\s*(\d+)\s*\|\s*TP:\s*(\d+)"
)


def strip_outputs(nb: nbformat.NotebookNode) -> nbformat.NotebookNode:
    """Return a deep copy of a notebook with all cached outputs and counts cleared."""
    clean_nb = copy.deepcopy(nb)
    for cell in clean_nb.cells:
        if cell.cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return clean_nb


def execute_notebook_fresh(
    notebook_path: Path = NOTEBOOK_PATH,
    timeout: int = 300,
) -> nbformat.NotebookNode:
    """Execute a notebook from top to bottom in a fresh Jupyter kernel."""
    if not notebook_path.exists():
        raise FileNotFoundError(f"Public notebook not found at {notebook_path}")

    raw_nb = nbformat.read(notebook_path, as_version=4)
    fresh_nb = strip_outputs(raw_nb)

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    client = nbclient.NotebookClient(
        fresh_nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    return client.execute()


def collect_output_text(cell: nbformat.NotebookNode) -> str:
    """Extract all textual output rendered by a single code cell."""
    chunks: list[str] = []
    for output in cell.get("outputs", []):
        output_type = output.get("output_type")
        if output_type == "stream":
            chunks.append(str(output.get("text", "")))
        elif output_type in {"execute_result", "display_data"}:
            data = output.get("data", {})
            for mime_type in ("text/plain", "text/html", "text/markdown"):
                if mime_type in data:
                    chunks.append(str(data[mime_type]))
        elif output_type == "error":
            chunks.append(str(output.get("ename", "")))
            chunks.append(str(output.get("evalue", "")))
            chunks.extend(str(line) for line in output.get("traceback", []))
    return "\n".join(chunks)


def collect_all_notebook_text(nb: nbformat.NotebookNode) -> list[tuple[str, str]]:
    """Return (location, text) pairs covering all cell sources and outputs."""
    items: list[tuple[str, str]] = []
    for idx, cell in enumerate(nb.cells):
        items.append((f"cell[{idx}].source ({cell.cell_type})", str(cell.source)))
        if cell.cell_type == "code":
            out_text = collect_output_text(cell)
            if out_text:
                items.append((f"cell[{idx}].outputs", out_text))
    return items


@pytest.fixture(scope="module")
def executed_notebook() -> nbformat.NotebookNode:
    """Execute the public notebook once in a cold kernel for all contract tests."""
    return execute_notebook_fresh(NOTEBOOK_PATH)


def test_notebook_executes_cleanly_top_to_bottom(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Every code cell executes in order with zero error outputs."""
    code_cells = [c for c in executed_notebook.cells if c.cell_type == "code"]
    assert len(code_cells) > 0, "Notebook must contain executable code cells."

    for idx, cell in enumerate(code_cells, start=1):
        assert cell.execution_count == idx, (
            f"Code cell {idx} did not execute sequentially (got {cell.execution_count})."
        )
        errors = [o for o in cell.outputs if o.get("output_type") == "error"]
        assert not errors, f"Code cell {idx} produced error outputs: {errors}"


def test_zero_cyrillic_anywhere_in_public_notebook(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Public notebook contains strictly English text (no Cyrillic in source or outputs)."""
    violations: list[str] = []
    for location, text in collect_all_notebook_text(executed_notebook):
        match = CYRILLIC_RE.search(text)
        if match:
            violations.append(f"{location}: found Cyrillic char {match.group(0)!r}")
    assert not violations, "Cyrillic text detected in public notebook:\n" + "\n".join(violations)


def test_no_local_paths_api_keys_or_private_study_references(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Notebook has no local desktop paths, API credentials, or private study note references."""
    violations: list[str] = []
    for location, text in collect_all_notebook_text(executed_notebook):
        for label, pattern in FORBIDDEN_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(f"{location}: forbidden {label} ({match.group(0)!r})")
    assert not violations, "Forbidden patterns detected:\n" + "\n".join(violations)


def test_course_header_and_problem_statement(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Opening Markdown header includes CMPE464, Student placeholders, and churn problem statement."""
    assert executed_notebook.cells, "Notebook must not be empty."
    first_cell = executed_notebook.cells[0]
    assert first_cell.cell_type == "markdown", "First cell must be a Markdown header cell."

    header_text = str(first_cell.source)
    assert "CMPE464" in header_text, "Header must include course identifier CMPE464."
    assert "Student Name" in header_text, "Header must include an explicit Student Name placeholder."
    assert "Student ID" in header_text, "Header must include an explicit Student ID placeholder."

    all_markdown = "\n".join(
        str(c.source) for c in executed_notebook.cells if c.cell_type == "markdown"
    ).lower()
    assert "churn" in all_markdown, "Markdown must present the customer churn problem statement."
    assert "binary classification" in all_markdown, (
        "Problem statement must frame Telco Customer Churn as a binary classification task."
    )


def test_public_url_loading_and_standard_colab_packages(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Data loads from a public HTTPS URL using only standard Colab packages."""
    code_sources = [str(c.source) for c in executed_notebook.cells if c.cell_type == "code"]
    joined_code = "\n".join(code_sources)

    assert "https://" in joined_code, "Dataset must be loaded from a public HTTPS URL."
    assert "pip install" not in joined_code.lower(), (
        "Notebook must rely on standard Colab packages without extra pip installs."
    )

    imported_roots: set[str] = set()
    for src in code_sources:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])

    unexpected = sorted(imported_roots - ALLOWED_COLAB_IMPORTS)
    assert not unexpected, f"Unexpected non-Colab imports detected: {unexpected}"


def collect_all_code_outputs(nb: nbformat.NotebookNode) -> str:
    """Return concatenated textual outputs across all code cells."""
    return "\n".join(collect_output_text(c) for c in nb.cells if c.cell_type == "code")


def collect_image_outputs(cells: list[nbformat.NotebookNode]) -> list[str]:
    """Return all non-empty base64 PNG payloads rendered across the given cells."""
    images: list[str] = []
    for cell in cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") in {"display_data", "execute_result"}:
                png_data = output.get("data", {}).get("image/png")
                if isinstance(png_data, str) and len(png_data.strip()) > 0:
                    images.append(png_data)
    return images


def parse_split_matrices(all_outputs: str, prefix: str) -> dict[str, dict[str, int]]:
    """Parse '<prefix> <Split> matrix: (rows, cols) | NaN: nans' summaries and verify invariants."""
    pattern = re.compile(
        rf"{re.escape(prefix)}\s+(Train|Validation|Test)\s+matrix:\s*\((\d+),\s*(\d+)\)\s*\|\s*NaN:\s*(\d+)"
    )
    matches = pattern.findall(all_outputs)
    parsed = {
        name: {"rows": int(rows), "cols": int(cols), "nans": int(nans)}
        for name, rows, cols, nans in matches
    }
    assert set(parsed.keys()) == {"Train", "Validation", "Test"}, (
        f"Expected {prefix.lower()} matrix summaries for Train, Validation, and Test; found {parsed}."
    )
    assert parsed["Train"]["rows"] == 4930
    assert parsed["Validation"]["rows"] == 1056
    assert parsed["Test"]["rows"] == 1057

    col_counts = {stats["cols"] for stats in parsed.values()}
    assert len(col_counts) == 1, f"Inconsistent {prefix.lower()} column counts across splits: {parsed}"

    for split_name, stats in parsed.items():
        assert stats["nans"] == 0, f"Remaining NaN values found in {prefix.lower()} {split_name}: {stats['nans']}"
    return parsed


def test_deterministic_cleanup_and_stratified_split_contract(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Deterministic cleanup and stratified 70/15/15 split match dataset invariants."""
    all_outputs = collect_all_code_outputs(executed_notebook)

    total_match = TOTAL_CLEANED_RE.search(all_outputs)
    assert total_match is not None, "Expected cleaned dataset row count summary in notebook output."
    total_rows = int(total_match.group(1))
    assert total_rows == 7043, f"Expected 7,043 cleaned customer records, got {total_rows}."

    missing_tc_match = MISSING_TOTAL_CHARGES_RE.search(all_outputs)
    assert missing_tc_match is not None, "Expected TotalCharges missing-value count in output."
    assert int(missing_tc_match.group(1)) == 11, (
        f"Expected 11 parsed NaN values in TotalCharges, got {missing_tc_match.group(1)}."
    )

    dup_match = DUPLICATE_RECORDS_RE.search(all_outputs)
    assert dup_match is not None, "Expected duplicate customer record audit in output."
    assert int(dup_match.group(1)) == 0, (
        f"Expected 0 exact duplicate customer records, got {dup_match.group(1)}."
    )

    split_matches = SPLIT_ROW_RE.findall(all_outputs)
    parsed_splits = {
        name: {
            "rows": int(rows),
            "pct": float(pct),
            "neg": int(neg),
            "pos": int(pos),
            "pos_rate": float(pos_rate),
        }
        for name, rows, pct, neg, pos, pos_rate in split_matches
    }
    assert set(parsed_splits.keys()) == {"Train", "Validation", "Test"}, (
        f"Expected Train, Validation, and Test split rows in output; found {parsed_splits}."
    )

    split_total = sum(s["rows"] for s in parsed_splits.values())
    assert split_total == total_rows, (
        f"Split counts sum to {split_total}, expected {total_rows}."
    )

    expected_ratios = {"Train": 70.0, "Validation": 15.0, "Test": 15.0}
    total_pos = sum(s["pos"] for s in parsed_splits.values())
    total_neg = sum(s["neg"] for s in parsed_splits.values())
    assert total_pos == 1869 and total_neg == 5174, (
        f"Unexpected overall class counts: pos={total_pos}, neg={total_neg}."
    )

    overall_pos_rate = (total_pos / total_rows) * 100.0
    for split_name, expected_pct in expected_ratios.items():
        stats = parsed_splits[split_name]
        assert stats["neg"] + stats["pos"] == stats["rows"], (
            f"{split_name} class counts do not sum to split size."
        )
        assert abs(stats["pct"] - expected_pct) < 0.2, (
            f"{split_name} share {stats['pct']}% deviates from expected {expected_pct}%."
        )
        assert abs(stats["pos_rate"] - overall_pos_rate) < 0.5, (
            f"{split_name} churn rate {stats['pos_rate']}% is not properly stratified "
            f"(overall {overall_pos_rate:.2f}%)."
        )


def test_section1_eda_audit_and_outlier_inspection(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Section 1 verifies TotalCharges missingness vs tenure==0 and documents IQR outlier inspection."""
    all_outputs = collect_all_code_outputs(executed_notebook)
    all_markdown = "\n".join(
        str(c.source) for c in executed_notebook.cells if c.cell_type == "markdown"
    ).lower()

    zero_tenure_match = ZERO_TENURE_MISSING_RE.search(all_outputs)
    assert zero_tenure_match is not None, (
        "Expected missing TotalCharges vs tenure == 0 verification in notebook output."
    )
    assert int(zero_tenure_match.group(1)) == 11 and int(zero_tenure_match.group(2)) == 11, (
        f"Expected all 11 missing TotalCharges rows to have tenure == 0, got {zero_tenure_match.group(0)}."
    )

    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        assert col in all_outputs, f"Expected numeric summary/outlier inspection output for {col}."

    assert "iqr" in all_markdown and "outlier" in all_markdown, (
        "Markdown must explain the IQR outlier inspection and handling decision."
    )
    assert "duplicate" in all_markdown, (
        "Markdown must summarize the duplicate audit findings."
    )


def test_section1_renders_non_empty_eda_plots(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Section 1 renders at least three non-empty embedded EDA plots (outliers, categorical, numeric)."""
    images = collect_image_outputs(executed_notebook.cells)
    assert len(images) >= 3, (
        f"Expected at least 3 rendered EDA plots (image/png), found {len(images)}."
    )


def test_section1_feature_engineering_and_leakage_free_preprocessing(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Section 1 engineers business features and produces leakage-free processed split matrices."""
    code_sources = [str(c.source) for c in executed_notebook.cells if c.cell_type == "code"]
    joined_code = "\n".join(code_sources)
    all_outputs = collect_all_code_outputs(executed_notebook)

    # Verify leakage-free fitting discipline and unseen-category safety
    assert 'handle_unknown="ignore"' in joined_code or "handle_unknown='ignore'" in joined_code, (
        "Categorical encoder must safely handle unseen categories via handle_unknown='ignore'."
    )
    assert not re.search(r"\.fit(?:_transform)?\s*\(\s*X_(?:val|test)", joined_code), (
        "Data leakage detected: preprocessor must never be fitted on validation or test splits."
    )

    # Verify engineered business features are reported in outputs
    assert "Engineered features added:" in all_outputs, (
        "Expected engineered business features summary in Section 1 output."
    )

    # Verify processed matrices across all three splits have matching columns and zero NaNs
    parsed_matrices = parse_split_matrices(all_outputs, "Processed")
    n_cols = parsed_matrices["Train"]["cols"]
    assert n_cols > 22, f"Expected expanded one-hot + engineered feature matrix, got {n_cols} cols."


def get_section_cells(
    nb: nbformat.NotebookNode,
    section_marker: str,
    stop_pattern: str = r"^##\s+section\s+\d+",
) -> list[nbformat.NotebookNode]:
    """Return cells from section_marker up to the next matching boundary heading."""
    marker_lower = section_marker.lower()
    start_idx: int | None = None
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown" and marker_lower in str(cell.source).lower():
            start_idx = idx
            break
    if start_idx is None:
        raise AssertionError(f"Could not find Markdown section matching {section_marker!r}.")

    boundary_re = re.compile(stop_pattern, re.IGNORECASE | re.MULTILINE)
    end_idx = len(nb.cells)
    for idx in range(start_idx + 1, len(nb.cells)):
        cell = nb.cells[idx]
        if cell.cell_type == "markdown" and boundary_re.search(str(cell.source)):
            end_idx = idx
            break
    return nb.cells[start_idx:end_idx]


def test_section2_feature_selection_narrative_and_no_pca(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Section 2 documents Pearson collinearity, Mutual Information pruning, and why PCA is avoided."""
    sec2_cells = get_section_cells(executed_notebook, "## section 2")
    sec2_markdown = "\n".join(
        str(c.source) for c in sec2_cells if c.cell_type == "markdown"
    ).lower()
    sec2_code = "\n".join(
        str(c.source) for c in sec2_cells if c.cell_type == "code"
    )
    all_code = "\n".join(str(c.source) for c in executed_notebook.cells if c.cell_type == "code")

    assert "pearson" in sec2_markdown and "correlation" in sec2_markdown, (
        "Section 2 Markdown must explain Pearson correlation analysis."
    )
    for col in ("tenure", "monthlycharges", "totalcharges"):
        assert col in sec2_markdown, (
            f"Section 2 Markdown must explicitly discuss collinearity involving {col}."
        )
    assert "mutual information" in sec2_markdown, (
        "Section 2 Markdown must explain Mutual Information feature ranking."
    )
    assert "pca" in sec2_markdown and "interpretability" in sec2_markdown, (
        "Section 2 Markdown must justify why feature selection was preferred over PCA for interpretability."
    )

    assert "mutual_info_classif" in sec2_code, (
        "Section 2 must compute Mutual Information via sklearn.feature_selection.mutual_info_classif."
    )
    assert not re.search(r"\bPCA\b", all_code), (
        "PCA must not be introduced into the main predictive pipeline."
    )
    assert not re.search(
        r"mutual_info_classif\s*\([^)]*(?:X_val|X_test|y_val|y_test)",
        sec2_code,
    ), "Data leakage detected: Mutual Information must be computed strictly on the training split."


def test_section2_renders_correlation_and_mutual_information_plots(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Section 2 renders both the Pearson correlation heatmap and the Mutual Information bar chart."""
    sec2_cells = get_section_cells(executed_notebook, "## section 2")
    sec2_images = collect_image_outputs(sec2_cells)

    assert len(sec2_images) >= 2, (
        f"Expected at least 2 rendered plots in Section 2 (heatmap + MI bar chart), found {len(sec2_images)}."
    )


def test_section2_selected_matrices_consistent_and_leakage_free(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Selected feature subset is applied consistently across train, validation, and test splits."""
    all_outputs = collect_all_code_outputs(executed_notebook)

    processed_cols = parse_split_matrices(all_outputs, "Processed")["Train"]["cols"]

    summary_match = SELECTED_FEATURES_SUMMARY_RE.search(all_outputs)
    assert summary_match is not None, (
        "Expected Section 2 feature retention/pruning summary in notebook output."
    )
    retained_count = int(summary_match.group(1))
    total_count = int(summary_match.group(2))
    pruned_count = int(summary_match.group(3))
    assert total_count == processed_cols, (
        f"Feature selection total ({total_count}) does not match processed columns ({processed_cols})."
    )
    assert retained_count + pruned_count == total_count, (
        f"Retained ({retained_count}) + pruned ({pruned_count}) != total ({total_count})."
    )
    assert retained_count > 0, "At least one feature must be retained after feature selection."

    parsed_selected = parse_split_matrices(all_outputs, "Selected")
    assert parsed_selected["Train"]["cols"] == retained_count, (
        f"Selected column count ({parsed_selected['Train']['cols']}) != retained ({retained_count})."
    )


@pytest.fixture(scope="module")
def section3a_cells(executed_notebook: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    """Return cells belonging to Section 3A (XGBoost), stopping before Section 3B or Section 4."""
    return get_section_cells(
        executed_notebook,
        "### 3a",
        stop_pattern=r"^(?:###\s+3b|##\s+section\s+\d+)",
    )


def test_section3a_xgboost_justification_imbalance_and_no_test_leakage(
    executed_notebook: nbformat.NotebookNode,
    section3a_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3A justifies XGBoost, uses native class weighting, and never touches the test split."""
    sec3a_markdown = "\n".join(
        str(c.source) for c in section3a_cells if c.cell_type == "markdown"
    ).lower()
    sec3a_code = "\n".join(
        str(c.source) for c in section3a_cells if c.cell_type == "code"
    )
    all_code = "\n".join(
        str(c.source) for c in executed_notebook.cells if c.cell_type == "code"
    )

    assert "xgboost" in sec3a_markdown and "tabular" in sec3a_markdown, (
        "Section 3A Markdown must justify XGBoost for this tabular binary classification dataset."
    )
    assert "scale_pos_weight" in sec3a_markdown, (
        "Section 3A Markdown must document native imbalance weighting via scale_pos_weight."
    )
    assert "XGBClassifier" in sec3a_code, (
        "Section 3A must train XGBoost using xgboost.XGBClassifier."
    )
    assert "scale_pos_weight" in sec3a_code, (
        "Section 3A must pass training-derived scale_pos_weight to XGBClassifier."
    )
    assert "early_stopping_rounds" in sec3a_code, (
        "Section 3A must configure early stopping monitored on the validation split."
    )
    assert not re.search(r"\b(?:SMOTE|ADASYN|imblearn)\b", all_code, re.IGNORECASE), (
        "Synthetic oversampling (SMOTE/ADASYN) is out of scope and must not be used."
    )
    assert not re.search(r"\b(?:X_test|y_test)\w*\b", sec3a_code), (
        "Data leakage detected: held-out test split must remain completely untouched in Section 3A."
    )


def test_section3a_xgboost_tuning_comparison_and_threshold_optimization(
    section3a_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3A tunes 4-6 XGBoost configs on validation and optimizes the validation threshold."""
    sec3a_outputs = "\n".join(
        collect_output_text(c) for c in section3a_cells if c.cell_type == "code"
    )

    weight_match = XGB_SCALE_POS_WEIGHT_RE.search(sec3a_outputs)
    assert weight_match is not None, (
        "Expected training-derived scale_pos_weight summary in Section 3A output."
    )
    scale_pos_weight = float(weight_match.group(1))
    assert 2.70 <= scale_pos_weight <= 2.85, (
        f"Expected scale_pos_weight near ~2.77 (neg/pos on train), got {scale_pos_weight}."
    )

    cfg_match = XGB_CONFIG_COUNT_RE.search(sec3a_outputs)
    assert cfg_match is not None, (
        "Expected count of evaluated XGBoost tuning configurations in Section 3A output."
    )
    n_configs = int(cfg_match.group(1))
    assert 4 <= n_configs <= 6, (
        f"Expected 4 to 6 XGBoost hyperparameter configurations, got {n_configs}."
    )

    auc_match = XGB_BEST_VAL_AUC_RE.search(sec3a_outputs)
    assert auc_match is not None, (
        "Expected best XGBoost validation ROC-AUC summary in Section 3A output."
    )
    best_val_auc = float(auc_match.group(1))
    assert 0.80 <= best_val_auc <= 0.95, (
        f"Best XGBoost validation ROC-AUC ({best_val_auc}) outside sane bounds [0.80, 0.95]."
    )

    thr_match = XGB_BEST_THRESHOLD_RE.search(sec3a_outputs)
    assert thr_match is not None, (
        "Expected best XGBoost validation threshold and metrics summary in Section 3A output."
    )
    best_threshold = float(thr_match.group(1))
    val_f1 = float(thr_match.group(2))
    val_precision = float(thr_match.group(3))
    val_recall = float(thr_match.group(4))
    assert 0.15 <= best_threshold <= 0.85, (
        f"Chosen validation threshold ({best_threshold}) outside sane bounds [0.15, 0.85]."
    )
    for metric_name, metric_val in [
        ("Val F1", val_f1),
        ("Val Precision", val_precision),
        ("Val Recall", val_recall),
    ]:
        assert 0.45 <= metric_val <= 0.95, (
            f"Best XGBoost {metric_name} ({metric_val}) outside sane bounds [0.45, 0.95]."
        )


def test_section3a_xgboost_renders_learning_curve_and_feature_importance_plots(
    section3a_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3A renders both the logloss learning curve and top feature importances plots."""
    sec3a_images = collect_image_outputs(section3a_cells)
    assert len(sec3a_images) >= 2, (
        f"Expected at least 2 rendered plots in Section 3A (learning curve + feature importances), "
        f"found {len(sec3a_images)}."
    )


@pytest.fixture(scope="module")
def section3b_cells(executed_notebook: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    """Return cells belonging to Section 3B (Keras MLP), stopping before Section 4."""
    return get_section_cells(
        executed_notebook,
        "### 3b",
        stop_pattern=r"^##\s+section\s+\d+",
    )


def test_section3b_mlp_architecture_imbalance_callbacks_and_no_test_leakage(
    section3b_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3B documents MLP architecture, uses balanced class weights and callbacks, and avoids test leakage."""
    sec3b_markdown = "\n".join(
        str(c.source) for c in section3b_cells if c.cell_type == "markdown"
    ).lower()
    sec3b_code = "\n".join(
        str(c.source) for c in section3b_cells if c.cell_type == "code"
    )

    for term in (
        "dense",
        "relu",
        "batch normalization",
        "dropout",
        "sigmoid",
        "binary cross-entropy",
        "adam",
        "class weight",
    ):
        assert term in sec3b_markdown, (
            f"Section 3B Markdown must explain {term!r} in the custom MLP architecture justification."
        )

    assert "tensorflow" in sec3b_code or "keras" in sec3b_code, (
        "Section 3B must implement the custom MLP using TensorFlow/Keras."
    )
    assert "BatchNormalization" in sec3b_code, (
        "Section 3B custom MLP must include BatchNormalization layers."
    )
    assert "Dropout" in sec3b_code, (
        "Section 3B custom MLP must include Dropout regularization."
    )
    assert "EarlyStopping" in sec3b_code and "restore_best_weights=True" in sec3b_code, (
        "Section 3B must use EarlyStopping with restore_best_weights=True."
    )
    assert "ReduceLROnPlateau" in sec3b_code, (
        "Section 3B must use ReduceLROnPlateau learning-rate scheduling."
    )
    assert "class_weight" in sec3b_code, (
        "Section 3B must pass training-derived balanced class_weight during training."
    )
    assert "set_random_seed" in sec3b_code or "set_seed" in sec3b_code, (
        "Section 3B must set reproducible TensorFlow/Keras random seeds."
    )
    assert not re.search(r"\b(?:X_test|y_test)\w*\b", sec3b_code), (
        "Data leakage detected: held-out test split must remain completely untouched in Section 3B."
    )


def test_section3b_mlp_tuning_comparison_and_threshold_optimization(
    section3b_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3B tunes 4-6 MLP configs on validation and optimizes the validation threshold."""
    sec3b_outputs = "\n".join(
        collect_output_text(c) for c in section3b_cells if c.cell_type == "code"
    )

    weight_match = MLP_CLASS_WEIGHT_RE.search(sec3b_outputs)
    assert weight_match is not None, (
        "Expected training-derived balanced class_weight summary in Section 3B output."
    )
    w_neg = float(weight_match.group(1))
    w_pos = float(weight_match.group(2))
    assert 0.65 <= w_neg <= 0.72, (
        f"Expected balanced class weight for class 0 near ~0.68, got {w_neg}."
    )
    assert 1.80 <= w_pos <= 1.95, (
        f"Expected balanced class weight for class 1 near ~1.88, got {w_pos}."
    )

    cfg_match = MLP_CONFIG_COUNT_RE.search(sec3b_outputs)
    assert cfg_match is not None, (
        "Expected count of evaluated MLP tuning configurations in Section 3B output."
    )
    n_configs = int(cfg_match.group(1))
    assert 4 <= n_configs <= 6, (
        f"Expected 4 to 6 MLP hyperparameter configurations, got {n_configs}."
    )

    auc_match = MLP_BEST_VAL_AUC_RE.search(sec3b_outputs)
    assert auc_match is not None, (
        "Expected best MLP validation ROC-AUC summary in Section 3B output."
    )
    best_val_auc = float(auc_match.group(1))
    assert 0.80 <= best_val_auc <= 0.95, (
        f"Best MLP validation ROC-AUC ({best_val_auc}) outside sane bounds [0.80, 0.95]."
    )

    thr_match = MLP_BEST_THRESHOLD_RE.search(sec3b_outputs)
    assert thr_match is not None, (
        "Expected best MLP validation threshold and metrics summary in Section 3B output."
    )
    best_threshold = float(thr_match.group(1))
    val_f1 = float(thr_match.group(2))
    val_precision = float(thr_match.group(3))
    val_recall = float(thr_match.group(4))
    assert 0.15 <= best_threshold <= 0.85, (
        f"Chosen MLP validation threshold ({best_threshold}) outside sane bounds [0.15, 0.85]."
    )
    for metric_name, metric_val in [
        ("Val F1", val_f1),
        ("Val Precision", val_precision),
        ("Val Recall", val_recall),
    ]:
        assert 0.45 <= metric_val <= 0.95, (
            f"Best MLP {metric_name} ({metric_val}) outside sane bounds [0.45, 0.95]."
        )


def test_section3b_mlp_renders_learning_curve_plots(
    section3b_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 3B renders training vs. validation loss and ROC-AUC learning-curve plots."""
    sec3b_images = collect_image_outputs(section3b_cells)
    assert len(sec3b_images) >= 1, (
        f"Expected at least 1 rendered learning-curve figure in Section 3B, found {len(sec3b_images)}."
    )


@pytest.fixture(scope="module")
def section4_cells(executed_notebook: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    """Return cells belonging to Section 4 (Single-Pass Test Evaluation & Discussion)."""
    return get_section_cells(executed_notebook, "## section 4")


def test_section4_single_pass_test_evaluation_and_summary_metrics(
    executed_notebook: nbformat.NotebookNode,
    section3a_cells: list[nbformat.NotebookNode],
    section3b_cells: list[nbformat.NotebookNode],
    section4_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 4 evaluates both frozen models once on test using fixed validation thresholds."""
    sec4_code = "\n".join(str(c.source) for c in section4_cells if c.cell_type == "code")
    sec4_outputs = "\n".join(
        collect_output_text(c) for c in section4_cells if c.cell_type == "code"
    )
    sec3a_outputs = "\n".join(
        collect_output_text(c) for c in section3a_cells if c.cell_type == "code"
    )
    sec3b_outputs = "\n".join(
        collect_output_text(c) for c in section3b_cells if c.cell_type == "code"
    )

    # Ensure single-pass evaluation: no model fitting or threshold sweeps on the test split
    assert not re.search(r"\.fit\s*\(", sec4_code), (
        "Data leakage detected: models must never be fitted or refitted in Section 4."
    )
    assert "best_xgb_threshold" in sec4_code and "best_mlp_threshold" in sec4_code, (
        "Section 4 must apply the frozen validation-selected thresholds from Section 3."
    )
    assert sec4_code.count("best_xgb_model.predict_proba(") == 1, (
        "XGBoost must be evaluated exactly once on the held-out test split."
    )
    assert sec4_code.count("best_mlp_model.predict(") == 1, (
        "Keras MLP must be evaluated exactly once on the held-out test split."
    )

    # Verify frozen thresholds match Section 3A / 3B validation-selected thresholds
    xgb_val_thr_match = XGB_BEST_THRESHOLD_RE.search(sec3a_outputs)
    mlp_val_thr_match = MLP_BEST_THRESHOLD_RE.search(sec3b_outputs)
    assert xgb_val_thr_match is not None and mlp_val_thr_match is not None
    expected_thresholds = {
        "XGBoost": float(xgb_val_thr_match.group(1)),
        "Keras MLP": float(mlp_val_thr_match.group(1)),
    }

    eval_matches = TEST_EVAL_RE.findall(sec4_outputs)
    parsed_evals = {
        model_name: {
            "threshold": float(thr),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "roc_auc": float(auc),
        }
        for model_name, thr, acc, prec, rec, f1, auc in eval_matches
    }
    assert set(parsed_evals.keys()) == {"XGBoost", "Keras MLP"}, (
        f"Expected Section 4 test metrics for both XGBoost and Keras MLP; found {parsed_evals}."
    )

    for model_name, metrics in parsed_evals.items():
        assert abs(metrics["threshold"] - expected_thresholds[model_name]) < 1e-6, (
            f"{model_name} test threshold ({metrics['threshold']}) does not match "
            f"validation-selected threshold ({expected_thresholds[model_name]})."
        )
        assert 0.80 <= metrics["roc_auc"] <= 0.95, (
            f"{model_name} Test ROC-AUC ({metrics['roc_auc']}) outside sane bounds [0.80, 0.95]."
        )
        assert 0.65 <= metrics["accuracy"] <= 0.90, (
            f"{model_name} Test Accuracy ({metrics['accuracy']}) outside sane bounds [0.65, 0.90]."
        )
        for metric_key in ("precision", "recall", "f1"):
            assert 0.45 <= metrics[metric_key] <= 0.95, (
                f"{model_name} Test {metric_key} ({metrics[metric_key]}) outside sane bounds [0.45, 0.95]."
            )

    # Verify confusion matrix totals match exact held-out test split counts
    all_outputs = collect_all_code_outputs(executed_notebook)
    split_matches = {
        name: (int(rows), int(neg), int(pos))
        for name, rows, _pct, neg, pos, _rate in SPLIT_ROW_RE.findall(all_outputs)
    }
    expected_test_rows, expected_test_neg, expected_test_pos = split_matches["Test"]

    cm_matches = TEST_CM_RE.findall(sec4_outputs)
    parsed_cms = {
        model_name: (int(tn), int(fp), int(fn), int(tp))
        for model_name, tn, fp, fn, tp in cm_matches
    }
    assert set(parsed_cms.keys()) == {"XGBoost", "Keras MLP"}, (
        f"Expected Section 4 confusion matrix counts for both models; found {parsed_cms}."
    )
    for model_name, (tn, fp, fn, tp) in parsed_cms.items():
        assert tn + fp + fn + tp == expected_test_rows, (
            f"{model_name} confusion matrix total ({tn + fp + fn + tp}) != test rows ({expected_test_rows})."
        )
        assert tn + fp == expected_test_neg and fn + tp == expected_test_pos, (
            f"{model_name} confusion matrix class totals do not match test split "
            f"(neg={expected_test_neg}, pos={expected_test_pos})."
        )


def test_section4_renders_confusion_matrices_and_roc_curves(
    section4_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 4 renders side-by-side confusion matrices and overlaid ROC curves with diagonal baseline."""
    sec4_code = "\n".join(str(c.source) for c in section4_cells if c.cell_type == "code")
    sec4_images = collect_image_outputs(section4_cells)

    assert "confusion_matrix" in sec4_code, "Section 4 must compute confusion matrices via sklearn."
    assert "roc_curve" in sec4_code, "Section 4 must compute overlaid ROC curves via sklearn."
    assert "test auc" in sec4_code.lower(), (
        "Overlaid ROC curve figure must display Test AUC values in the legend."
    )
    assert "random classifier" in sec4_code.lower(), (
        "Overlaid ROC curve figure must include the random-classifier diagonal baseline."
    )
    assert len(sec4_images) >= 2, (
        f"Expected at least 2 rendered figures in Section 4 (confusion matrices + overlaid ROC curves), "
        f"found {len(sec4_images)}."
    )


def test_section4_comparative_discussion_and_business_recommendations(
    section4_cells: list[nbformat.NotebookNode],
) -> None:
    """Section 4 provides a grounded English comparative discussion, recommendations, and limitations."""
    sec4_markdown = "\n".join(
        str(c.source) for c in section4_cells if c.cell_type == "markdown"
    ).lower()

    assert "placeholder" not in sec4_markdown, "Section 4 Markdown still contains placeholder text."
    assert not re.search(r"\b(?:todo|tbd)\b", sec4_markdown), (
        "Section 4 Markdown must not contain unfinished TODO/TBD markers."
    )

    required_topics = [
        ("xgboost", "XGBoost comparison"),
        ("mlp", "Keras MLP comparison"),
        ("inductive bias", "tree-ensemble vs. neural-network inductive bias"),
        ("regularization", "regularization discussion"),
        ("interaction", "feature interactions discussion"),
        ("recommendation", "practical business recommendations"),
        ("limitation", "limitations discussion"),
    ]
    for keyword, description in required_topics:
        assert keyword in sec4_markdown, (
            f"Section 4 Markdown must cover {description} (missing keyword {keyword!r})."
        )


def test_final_deliverable_all_four_rubric_sections_and_total_plots(
    executed_notebook: nbformat.NotebookNode,
) -> None:
    """Public notebook includes all four rubric sections in order and all required embedded plots."""
    markdown_cells = [
        (idx, str(c.source).lower())
        for idx, c in enumerate(executed_notebook.cells)
        if c.cell_type == "markdown"
    ]

    markers = [
        "## section 1",
        "## section 2",
        "## section 3",
        "### 3a",
        "### 3b",
        "## section 4",
    ]
    positions: list[int] = []
    for marker in markers:
        pos = next((idx for idx, text in markdown_cells if marker in text), None)
        assert pos is not None, f"Missing required rubric section heading: {marker!r}."
        positions.append(pos)

    assert positions == sorted(positions), (
        f"Rubric sections are out of order: {list(zip(markers, positions))}."
    )

    total_images = collect_image_outputs(executed_notebook.cells)
    assert len(total_images) >= 10, (
        f"Expected at least 10 rendered plots across Sections 1-4 "
        f"(3 EDA + 2 Feature Selection + 2 XGBoost + 1 MLP + 2 Test Comparison), "
        f"found {len(total_images)}."
    )
