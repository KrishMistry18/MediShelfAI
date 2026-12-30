import { createFileRoute } from "@tanstack/react-router";
import { Brain, CircleAlert, ScanLine, ShieldCheck, Sparkles } from "lucide-react";
import { AppShell } from "@/components/AppShell";
import { ErrorState, LoadingState } from "@/components/States";
import {
  formatPercent,
  humanizeClassName,
  type ModelsOverview,
  type VisionTestMetrics,
} from "@/lib/api";
import { useModelsOverview } from "@/lib/queries";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/models")({
  head: () => ({
    meta: [
      { title: "Model Insights — MediShelf AI" },
      {
        name: "description",
        content:
          "Verified model evaluation artifacts, multimodal pipeline benchmarks, and scientific limitations for MediShelf AI.",
      },
      { property: "og:title", content: "Model Insights — MediShelf AI" },
    ],
  }),
  component: ModelsPage,
});

export function ModelsPage() {
  const models = useModelsOverview();

  return (
    <AppShell>
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        <div className="border-b border-border pb-6 flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div className="space-y-1">
            <h1 className="font-head text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
              Model Insights
            </h1>
            <p className="text-sm text-muted-foreground max-w-2xl font-sans">
              Reproducible benchmark results read directly from verified evaluation artifacts on
              disk. Missing, stale, or conflicting figures are withheld explicitly rather than
              replaced with defaults.
            </p>
          </div>

          {models.data && (
            <div className="font-mono text-[11px] sm:text-xs text-muted-foreground bg-card border border-border px-3.5 py-2 rounded-lg max-w-full shadow-xs flex flex-wrap items-center gap-x-2 gap-y-1">
              <span
                className={cn(
                  "size-2 rounded-full shrink-0",
                  models.data.vision.available && models.data.storage_risk.available
                    ? "bg-mint"
                    : "bg-warning",
                )}
              />
              <span className="text-foreground font-semibold break-all">
                {models.data.vision.architecture ?? "Vision unavailable"}
                {models.data.runtime?.vision_backend
                  ? ` (${models.data.runtime.vision_backend})`
                  : ""}
              </span>
              <span>•</span>
              <span className="text-foreground font-semibold break-all">
                {models.data.runtime?.ocr_engine ?? "OCR unavailable"}
              </span>
              <span>•</span>
              <span className="text-foreground font-semibold break-all">
                {models.data.storage_risk.algorithm ?? "Risk model unavailable"}
              </span>
            </div>
          )}
        </div>

        {models.isLoading && (
          <div className="py-16">
            <LoadingState label="Reading verified model artifacts from disk..." />
          </div>
        )}

        {models.isError && (
          <div className="py-8">
            <ErrorState error={models.error} onRetry={() => void models.refetch()} />
          </div>
        )}

        {models.isSuccess && <ModelsContent data={models.data} />}
      </div>
    </AppShell>
  );
}

type SavedSplit = {
  n?: number;
  top1_accuracy?: number;
  top1_hits?: number;
  top3_accuracy?: number;
  top3_hits?: number;
  macro_f1?: number;
  below_threshold?: number;
  mean_latency_ms?: number;
};

type SavedVerification = {
  generated_at?: string;
  integrity_status?: string;
  vision?: {
    checkpoint?: { path?: string; sha256?: string; size_bytes?: number };
    train?: SavedSplit;
    val?: SavedSplit;
    test?: SavedSplit;
    raw?: SavedSplit;
  };
  storage_risk?: {
    model_sha256?: string;
    dataset_sha256?: string;
    constant_features?: string[];
  };
};

function fmtNum(value: number | null | undefined, digits = 4): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function fmtHits(hits?: number, n?: number): string {
  return typeof hits === "number" && typeof n === "number" ? `(${hits}/${n})` : "";
}

function ModelsContent({ data }: { data: ModelsOverview }) {
  const {
    vision,
    storage_risk: risk,
    independent_verification: ivRaw,
    multimodal_evaluation: mm,
    multimodal_evaluation_tesseract: mmTess,
    runtime,
  } = data;
  const iv = (ivRaw ?? null) as SavedVerification | null;
  const integrityStatus = vision.test_metrics.integrity_status;
  const isConsistent = integrityStatus === "consistent_saved_artifacts";
  const displayMetrics: VisionTestMetrics = isConsistent ? vision.test_metrics : {};

  const perClass = displayMetrics.per_class ?? {};
  const confusion = displayMetrics.confusion_matrix ?? [];
  const confusionLabels = displayMetrics.class_names ?? vision.class_names;
  const sampleCount = vision.test_metrics.sample_count;

  const ivTest = iv?.vision?.test;
  const ivVal = iv?.vision?.val;
  const ivTrain = iv?.vision?.train;
  const ivRawSplit = iv?.vision?.raw;
  const ckptSha = iv?.vision?.checkpoint?.sha256 ?? displayMetrics.checkpoint_sha256;

  const topRiskFeatureEntry = Object.entries(risk.feature_importances)[0];
  const mmOcr = mm?.ocr_retrieval_ingredient_level;
  const mmFusion = mm?.end_to_end_fusion_api_scan;
  const mmTessOcr = mmTess?.ocr_retrieval_ingredient_level;
  const mmTessFusion = mmTess?.end_to_end_fusion_api_scan;

  return (
    <div className="space-y-10">
      {/* Integrity Gate Banner */}
      {!isConsistent && (
        <div
          role="status"
          className="rounded-xl border border-warning/40 bg-warning/10 p-4 text-sm text-foreground space-y-1"
        >
          <strong className="block">
            {integrityStatus === "stale"
              ? "Stale vision benchmark artifacts detected."
              : "Vision benchmark reconciliation required."}
          </strong>
          <p className="text-xs text-muted-foreground">
            Disputed, stale, or incomplete vision accuracy values are withheld until{" "}
            <code className="font-mono bg-secondary px-1 py-0.5 rounded">
              python tools/verify_models.py --write-metrics
            </code>{" "}
            regenerates consistent artifacts against the active checkpoint.
          </p>
          {(vision.test_metrics.integrity_issues ?? []).map((issue) => (
            <p key={issue} className="text-xs font-mono text-foreground/85">
              • {issue}
            </p>
          ))}
        </div>
      )}

      {/* =========================================================================
          1. MODEL SUMMARY CARDS (Vision, Multimodal Pipeline, Storage Risk)
         ========================================================================= */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Card 1: Vision Packaging Classifier */}
        <div className="rounded-xl border border-border bg-card p-6 space-y-5 shadow-xs flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-primary/10 text-primary">
                  <ScanLine className="size-4 text-mint" />
                </div>
                <div>
                  <h2 className="font-head text-base font-bold text-foreground">
                    Visual Packaging Classifier
                  </h2>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    {vision.architecture ?? "—"} • {vision.image_size ?? "—"}×
                    {vision.image_size ?? "—"} RGB
                  </span>
                </div>
              </div>
              <span className="rounded bg-mint/10 text-forest dark:text-mint px-2 py-0.5 font-mono text-[10px] font-bold">
                {vision.class_count ?? "—"} Classes
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Held-out Top-1
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(displayMetrics.top1_accuracy, 1)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground tnum">
                  {isConsistent && sampleCount != null
                    ? `${fmtHits(displayMetrics.top1_hits, sampleCount)} n=${sampleCount}`
                    : "Withheld"}
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Held-out Top-3
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(displayMetrics.top3_accuracy, 1)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground tnum">
                  {isConsistent && sampleCount != null
                    ? `${fmtHits(displayMetrics.top3_hits, sampleCount)} n=${sampleCount}`
                    : "Withheld"}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>Macro F1 Score:</span>
                <span className="text-foreground font-bold tnum">
                  {fmtNum(displayMetrics.macro_f1)}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Macro Precision / Recall:</span>
                <span className="text-foreground tnum">
                  {fmtNum(displayMetrics.macro_precision)} / {fmtNum(displayMetrics.macro_recall)}
                </span>
              </div>
              <div className="flex justify-between">
                <span>CPU Latency (saved run):</span>
                <span className="text-foreground tnum">
                  {ivTest?.mean_latency_ms == null
                    ? "—"
                    : `${fmtNum(ivTest.mean_latency_ms, 1)} ms`}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Checkpoint SHA-256:</span>
                <span className="text-foreground" title={ckptSha ?? ""}>
                  {ckptSha ? `${ckptSha.slice(0, 12)}…` : "—"}
                </span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60">
            Closed-set {vision.class_count ?? "—"}-class visual model; pair with OCR text for
            repackager labels.
          </div>
        </div>

        {/* Card 2: End-to-End Multimodal Pipeline */}
        <div className="rounded-xl border border-border bg-card p-6 space-y-5 shadow-xs flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-primary/10 text-primary">
                  <Sparkles className="size-4 text-mint" />
                </div>
                <div>
                  <h2 className="font-head text-base font-bold text-foreground">
                    Multimodal Research Benchmark
                  </h2>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    PyTorch + EasyOCR 1.7.2 + FTS5 (not Render OCR)
                  </span>
                </div>
              </div>
              <span className="rounded bg-mint/15 text-forest dark:text-mint px-2 py-0.5 font-mono text-[10px] font-bold">
                {mm?.sample_count != null ? `n=${mm.sample_count}` : "Pending"}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Exact-Product Prec.
                </span>
                <strong className="font-head text-2xl font-bold text-mint block mt-0.5 tnum">
                  {mmFusion?.identified_precision_exact_product_audited != null
                    ? formatPercent(mmFusion.identified_precision_exact_product_audited, 1)
                    : mmFusion?.identified_precision_ingredient != null
                      ? formatPercent(mmFusion.identified_precision_ingredient, 1)
                      : "—"}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground tnum">
                  {mmFusion?.identified_exact_audited_count != null
                    ? `${mmFusion.identified_exact_correct_physical ?? 0}/${mmFusion.identified_exact_audited_count} audited labels`
                    : mmFusion?.identified_count != null
                      ? `${mmFusion.identified_correct_ingredient ?? 0}/${mmFusion.identified_count} ingredient match`
                      : "Artifact unavailable"}
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  OCR Top-1 Recall
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {mmOcr?.top1_ingredient_recall != null
                    ? formatPercent(mmOcr.top1_ingredient_recall, 1)
                    : "—"}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground tnum">
                  {mmOcr?.top1_ingredient_hits != null && mm?.sample_count != null
                    ? `${mmOcr.top1_ingredient_hits}/${mm.sample_count} ingredient hits`
                    : "Artifact unavailable"}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>Ingredient Precision (ID):</span>
                <span className="text-foreground tnum">
                  {mmFusion?.identified_precision_ingredient != null &&
                  mmFusion?.identified_count != null
                    ? `${formatPercent(mmFusion.identified_precision_ingredient, 1)} (${mmFusion.identified_correct_ingredient ?? 0}/${mmFusion.identified_count})`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Prediction Coverage (ID+LIKELY):</span>
                <span className="text-foreground tnum">
                  {mmFusion?.prediction_coverage_id_plus_likely != null && mm?.sample_count != null
                    ? `${formatPercent(mmFusion.prediction_coverage_id_plus_likely, 1)} (${(mmFusion.identified_count ?? 0) + (mmFusion.likely_match_count ?? 0)}/${mm.sample_count})`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Ingredient-Only Partial:</span>
                <span className="text-foreground tnum">
                  {mmFusion?.partial_match_ingredient_only_count != null
                    ? `${mmFusion.partial_match_ingredient_only_count} scan(s)`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Abstention Rate (Non-ID):</span>
                <span className="text-foreground tnum">
                  {mmFusion?.abstention_rate != null && mm?.sample_count != null
                    ? `${formatPercent(mmFusion.abstention_rate, 1)} (${mmFusion.abstention_count ?? 0}/${mm.sample_count})`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Quality-Gate Rejection:</span>
                <span className="text-foreground tnum">
                  {mmFusion?.quality_gate_rejection_rate != null && mm?.sample_count != null
                    ? `${formatPercent(mmFusion.quality_gate_rejection_rate, 1)} (${mmFusion.quality_gate_rejected_count ?? 0}/${mm.sample_count})`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>False ID Rate (Wrong ID / N):</span>
                <span className="text-foreground tnum">
                  {mmFusion?.identified_false_id_rate_over_total != null && mm?.sample_count != null
                    ? `${formatPercent(mmFusion.identified_false_id_rate_over_total, 1)} (${mmFusion.identified_wrong_ingredient ?? 0}/${mm.sample_count})`
                    : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Mean Wall Latency (CPU):</span>
                <span className="text-foreground tnum">
                  {mmFusion?.mean_wall_latency_ms != null
                    ? `${fmtNum(mmFusion.mean_wall_latency_ms, 0)} ms`
                    : "—"}
                </span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60 space-y-1">
            <div>
              <strong className="text-foreground">Regression audit only</strong> (reused{" "}
              <code className="font-mono text-[10px]">ml/datasets/test</code>, not an independent
              post-development validation set).
            </div>
            <div>
              Reproduce:{" "}
              <code className="font-mono text-[10px]">
                {mm?.reproducible_command ?? "python tools/evaluate_multimodal.py"}
              </code>
            </div>
          </div>
        </div>

        {/* Card 3: Storage-Risk Classifier */}
        <div className="rounded-xl border border-border bg-card p-6 space-y-5 shadow-xs flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-primary/10 text-primary">
                  <Brain className="size-4 text-mint" />
                </div>
                <div>
                  <h2 className="font-head text-base font-bold text-foreground">
                    Storage-Risk Model
                  </h2>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    {risk.algorithm ?? "—"} • {risk.features.length} Features
                  </span>
                </div>
              </div>
              <span className="rounded bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300 px-2 py-0.5 font-mono text-[10px] font-bold">
                {risk.target_classes.length} Levels
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Synthetic Accuracy
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(risk.test_metrics.accuracy, 2)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Rule-derived labels
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Macro F1 Score
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {fmtNum(risk.test_metrics.macro_f1)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Held-out n={risk.splits["test_samples"] ?? "—"}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>Simulation Scenarios:</span>
                <span className="text-foreground tnum">
                  {risk.dataset_samples == null
                    ? "—"
                    : `${risk.dataset_samples.toLocaleString()} rows`}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Target Classes:</span>
                <span className="text-foreground">{risk.target_classes.join(" • ") || "—"}</span>
              </div>
              <div className="flex justify-between">
                <span>Top Driving Feature:</span>
                <span className="text-foreground font-semibold tnum">
                  {topRiskFeatureEntry
                    ? `${topRiskFeatureEntry[0]} (${formatPercent(topRiskFeatureEntry[1], 1)})`
                    : "—"}
                </span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60">
            Measures agreement with deterministic Python threshold rules, not clinical stability
            studies.
          </div>
        </div>
      </div>

      {/* =========================================================================
          2. SAVED SPLIT PROGRESSION & GENERALIZATION AUDIT TABLE
         ========================================================================= */}
      <div className="rounded-xl border border-border bg-card p-6 space-y-4 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-border">
          <div>
            <h3 className="font-head text-base font-bold text-foreground">
              Evaluation Split Provenance &amp; Generalization Audit
            </h3>
            <p className="text-xs text-muted-foreground">
              Direct recomputation from{" "}
              <code className="bg-secondary px-1 py-0.5 rounded font-mono text-[10px]">
                ml/artifacts/verification_report.json
              </code>
              . Training and combined rows are descriptive only and must not be cited as held-out
              generalization.
            </p>
          </div>
          <span className="font-mono text-xs text-primary font-bold">
            {iv?.integrity_status === "metrics_agree"
              ? "Verified: Artifacts Agree"
              : "Check Verification Gate"}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono border-collapse">
            <thead>
              <tr className="border-b border-border bg-secondary/30 text-[10px] uppercase text-muted-foreground">
                <th className="py-2.5 px-3 font-semibold">Split / Evaluation</th>
                <th className="py-2.5 px-3 font-semibold">Samples</th>
                <th className="py-2.5 px-3 font-semibold">Top-1</th>
                <th className="py-2.5 px-3 font-semibold">Top-3</th>
                <th className="py-2.5 px-3 font-semibold">Macro F1</th>
                <th className="py-2.5 px-3 font-semibold">Protocol Note</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Held-out Test (Vision Only)
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">n={ivTest?.n ?? "—"}</td>
                <td className="py-3 px-3 font-bold text-foreground tnum">
                  {formatPercent(ivTest?.top1_accuracy, 1)} {fmtHits(ivTest?.top1_hits, ivTest?.n)}
                </td>
                <td className="py-3 px-3 font-bold text-foreground tnum">
                  {formatPercent(ivTest?.top3_accuracy, 1)} {fmtHits(ivTest?.top3_hits, ivTest?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">{fmtNum(ivTest?.macro_f1)}</td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Primary closed-set visual benchmark (exact 10-class label match).
                </td>
              </tr>
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Validation Split (Vision Only)
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">n={ivVal?.n ?? "—"}</td>
                <td className="py-3 px-3 text-foreground tnum">
                  {formatPercent(ivVal?.top1_accuracy, 1)} {fmtHits(ivVal?.top1_hits, ivVal?.n)}
                </td>
                <td className="py-3 px-3 text-foreground tnum">
                  {formatPercent(ivVal?.top3_accuracy, 1)} {fmtHits(ivVal?.top3_hits, ivVal?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">{fmtNum(ivVal?.macro_f1)}</td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Separate DailyMed v3 cohort split (mostly unseen by active checkpoint).
                </td>
              </tr>
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Training Split (In-Sample)
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">n={ivTrain?.n ?? "—"}</td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {formatPercent(ivTrain?.top1_accuracy, 1)}{" "}
                  {fmtHits(ivTrain?.top1_hits, ivTrain?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {formatPercent(ivTrain?.top3_accuracy, 1)}{" "}
                  {fmtHits(ivTrain?.top3_hits, ivTrain?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {fmtNum(ivTrain?.macro_f1)}
                </td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Contains 196/200 legacy v2 cohort images; NOT held-out generalization.
                </td>
              </tr>
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Combined Raw Library (Descriptive)
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">n={ivRawSplit?.n ?? "—"}</td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {formatPercent(ivRawSplit?.top1_accuracy, 1)}{" "}
                  {fmtHits(ivRawSplit?.top1_hits, ivRawSplit?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {formatPercent(ivRawSplit?.top3_accuracy, 1)}{" "}
                  {fmtHits(ivRawSplit?.top3_hits, ivRawSplit?.n)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">
                  {fmtNum(ivRawSplit?.macro_f1)}
                </td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Union of train + val + test; descriptive fit only.
                </td>
              </tr>
              {mmFusion && (
                <tr className="bg-mint/5">
                  <td className="py-3 px-3 font-sans font-semibold text-forest dark:text-mint">
                    Research: PyTorch + EasyOCR 1.7.2
                  </td>
                  <td className="py-3 px-3 text-muted-foreground tnum">
                    n={mm?.sample_count ?? "—"}
                  </td>
                  <td className="py-3 px-3 font-bold text-mint tnum">
                    {mmFusion.identified_precision_exact_product_audited != null
                      ? `${formatPercent(mmFusion.identified_precision_exact_product_audited, 1)} exact`
                      : mmFusion.identified_precision_ingredient != null
                        ? `${formatPercent(mmFusion.identified_precision_ingredient, 1)} ing`
                        : "—"}
                  </td>
                  <td className="py-3 px-3 text-foreground tnum">
                    {mmFusion.correct_identification_rate_id_plus_likely != null
                      ? `${formatPercent(mmFusion.correct_identification_rate_id_plus_likely, 1)} cov`
                      : "—"}
                  </td>
                  <td className="py-3 px-3 text-muted-foreground tnum">
                    {mmFusion.abstention_rate != null
                      ? `${formatPercent(mmFusion.abstention_rate, 1)} abst`
                      : "—"}
                  </td>
                  <td className="py-3 px-3 font-sans text-foreground">
                    Reused regression audit (NOT independent post-dev validation). Audited exact:{" "}
                    {mmFusion.identified_exact_correct_physical ?? 0}/
                    {mmFusion.identified_exact_audited_count ?? 0}; unaudited:{" "}
                    {mmFusion.identified_exact_unaudited_count ?? 0}; ingredient-only partial:{" "}
                    {mmFusion.partial_match_ingredient_only_count ?? 0}; quality-gate skipped:{" "}
                    {mmFusion.quality_gate_rejected_count ?? 0}; wrong IDs:{" "}
                    {mmFusion.identified_wrong_ingredient ?? 0}.
                  </td>
                </tr>
              )}
              {mmTessFusion && (
                <tr className="bg-sky-50/70 dark:bg-sky-950/20">
                  <td className="py-3 px-3 font-sans font-semibold text-sky-900 dark:text-sky-300">
                    Production: ONNX + {mmTess?.runtime?.ocr_engine ?? "Tesseract"}
                  </td>
                  <td className="py-3 px-3 text-muted-foreground tnum">
                    n={mmTess?.sample_count ?? "—"}
                  </td>
                  <td className="py-3 px-3 font-bold text-sky-900 dark:text-sky-300 tnum">
                    {mmTessFusion.identified_precision_exact_product_audited != null
                      ? `${formatPercent(mmTessFusion.identified_precision_exact_product_audited, 1)} exact`
                      : "—"}
                  </td>
                  <td className="py-3 px-3 text-foreground tnum">
                    {mmTessFusion.prediction_coverage_id_plus_likely != null
                      ? `${formatPercent(mmTessFusion.prediction_coverage_id_plus_likely, 1)} cov`
                      : "—"}
                  </td>
                  <td className="py-3 px-3 text-muted-foreground tnum">
                    {mmTessFusion.abstention_rate != null
                      ? `${formatPercent(mmTessFusion.abstention_rate, 1)} abst`
                      : "—"}
                  </td>
                  <td className="py-3 px-3 font-sans text-foreground">
                    Separate production regression audit (Render Free / slim runtime). OCR Top-1:{" "}
                    {mmTessOcr?.top1_ingredient_recall != null
                      ? formatPercent(mmTessOcr.top1_ingredient_recall, 1)
                      : "—"}
                    ; audited exact: {mmTessFusion.identified_exact_correct_physical ?? 0}/
                    {mmTessFusion.identified_exact_audited_count ?? 0}; unaudited:{" "}
                    {mmTessFusion.identified_exact_unaudited_count ?? 0}; wrong IDs:{" "}
                    {mmTessFusion.identified_wrong_ingredient ?? 0}; mean latency:{" "}
                    {mmTessFusion.mean_wall_latency_ms != null
                      ? `${fmtNum(mmTessFusion.mean_wall_latency_ms, 0)} ms`
                      : "—"}
                    .
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Side-by-side active runtime attribution */}
        {runtime && (
          <div className="pt-3 border-t border-border flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground">
            <span>
              Active backend runtime:{" "}
              <strong className="text-foreground">{runtime.vision_backend}</strong> +{" "}
              <strong className="text-foreground">{runtime.ocr_engine}</strong> (
              {runtime.inference_mode}, max concurrency {runtime.max_concurrency})
            </span>
            <span>Benchmarks are strictly separated by engine — never transferred.</span>
          </div>
        )}
      </div>

      {/* =========================================================================
          3. SCIENTIFIC DISCLOSURES & DYNAMIC LIMITATIONS
         ========================================================================= */}
      <div className="rounded-xl border border-warning/40 bg-warning/10 p-5 text-xs leading-relaxed space-y-3 shadow-xs">
        <div className="flex items-center gap-2 text-warning font-bold">
          <CircleAlert className="size-4 shrink-0" />
          <span>Scientific Disclosures &amp; Methodological Limitations</span>
        </div>
        <p className="text-foreground/90 font-sans">{data.disclaimer}</p>
        {data.limitations.length > 0 && (
          <ul className="list-disc pl-5 space-y-1 text-[11px] text-muted-foreground font-sans">
            {data.limitations.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        )}
      </div>

      {/* =========================================================================
          4. PER-CLASS PERFORMANCE & FEATURE IMPORTANCES
         ========================================================================= */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-start">
        <div className="rounded-xl border border-border bg-card p-5 sm:p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between pb-3 border-b border-border">
            <div>
              <h3 className="font-head text-base font-bold text-foreground">
                Per-Class Vision Performance
              </h3>
              <p className="text-xs text-muted-foreground">
                Held-out test split (canonical alphabetical class order)
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground tnum">
              n={sampleCount ?? "—"}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-border text-[10px] text-muted-foreground uppercase">
                <tr>
                  <th className="pb-2 pr-3 font-semibold">Packaging Class</th>
                  <th className="pb-2 pr-3 font-semibold">Precision</th>
                  <th className="pb-2 pr-3 font-semibold">Recall</th>
                  <th className="pb-2 pr-3 font-semibold">F1 Score</th>
                  <th className="pb-2 font-semibold text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {Object.keys(perClass).length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-4 text-muted-foreground font-sans">
                      Per-class metrics withheld pending reconciliation.
                    </td>
                  </tr>
                )}
                {Object.entries(perClass).map(([cls, scores]) => (
                  <tr key={cls}>
                    <td className="py-2.5 pr-3 font-sans font-medium text-foreground">
                      {humanizeClassName(cls)}
                    </td>
                    <td className="py-2.5 pr-3 text-muted-foreground tnum">
                      {scores.precision.toFixed(2)}
                    </td>
                    <td className="py-2.5 pr-3 text-muted-foreground tnum">
                      {scores.recall.toFixed(2)}
                    </td>
                    <td className="py-2.5 pr-3 font-bold tnum">
                      <span
                        className={cn(
                          scores["f1-score"] >= 0.8
                            ? "text-mint"
                            : scores["f1-score"] >= 0.5
                              ? "text-warning"
                              : "text-destructive",
                        )}
                      >
                        {scores["f1-score"].toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2.5 text-right text-muted-foreground tnum">
                      {scores.support}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-border bg-card p-5 sm:p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between pb-3 border-b border-border">
            <div>
              <h3 className="font-head text-base font-bold text-foreground">
                Storage-Risk Feature Importance
              </h3>
              <p className="text-xs text-muted-foreground">
                Normalized feature weights in the fitted {risk.algorithm ?? "classifier"}
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground">
              {risk.features.length} Features
            </span>
          </div>

          <div className="space-y-3">
            {Object.entries(risk.feature_importances)
              .slice(0, 7)
              .map(([feat, wt]) => (
                <div key={feat} className="text-xs font-mono space-y-1">
                  <div className="flex justify-between">
                    <span className="text-foreground">{feat}</span>
                    <span className="text-primary font-bold tnum">{formatPercent(wt, 2)}</span>
                  </div>
                  <div className="h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                    <div
                      className="h-full bg-primary rounded-full"
                      style={{ width: `${Math.max(wt * 100, 1)}%` }}
                    />
                  </div>
                </div>
              ))}
          </div>

          {(iv?.storage_risk?.constant_features ?? []).length > 0 && (
            <p className="pt-3 border-t border-border text-[11px] text-muted-foreground leading-relaxed font-sans">
              <ShieldCheck className="inline size-3.5 mr-1 text-muted-foreground" />
              Zero-variance features in the simulation dataset (no effect on splits):{" "}
              <code className="font-mono text-[10px]">
                {iv?.storage_risk?.constant_features?.join(", ")}
              </code>
              .
            </p>
          )}
        </div>
      </div>

      {/* =========================================================================
          5. 10x10 CONFUSION MATRIX
         ========================================================================= */}
      {confusion.length > 0 && (
        <div className="rounded-xl border border-border bg-card p-5 sm:p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between pb-3 border-b border-border">
            <div>
              <h3 className="font-head text-base font-bold text-foreground">
                Vision Confusion Matrix (10×10)
              </h3>
              <p className="text-xs text-muted-foreground">
                Rows = Ground Truth Class • Columns = Predicted Class (Diagonal = Correct Hits)
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground tnum">
              {sampleCount ?? "—"} Samples
            </span>
          </div>

          <div className="overflow-x-auto pt-1">
            <ConfusionMatrixGrid matrix={confusion} labels={confusionLabels} />
          </div>
        </div>
      )}
    </div>
  );
}

function ConfusionMatrixGrid({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  return (
    <div className="min-w-[720px] text-xs font-mono">
      <div className="grid grid-cols-[180px_repeat(10,1fr)] gap-1.5 items-center pb-2 border-b border-border text-[10px] text-muted-foreground font-semibold">
        <div>Ground Truth Class</div>
        {labels.map((l, i) => (
          <div key={l} className="text-center font-bold" title={humanizeClassName(l)}>
            C{i + 1}
          </div>
        ))}
      </div>

      <div className="space-y-1.5 mt-2">
        {matrix.map((row, rIdx) => (
          <div
            key={labels[rIdx] ?? rIdx}
            className="grid grid-cols-[180px_repeat(10,1fr)] gap-1.5 items-center"
          >
            <div
              className="truncate text-[11px] text-foreground font-sans pr-2 font-medium"
              title={humanizeClassName(labels[rIdx] ?? "")}
            >
              {humanizeClassName(labels[rIdx] ?? "")}
            </div>
            {row.map((val, cIdx) => {
              const isDiagonal = rIdx === cIdx;
              const hasCount = val > 0;

              return (
                <div
                  key={`${rIdx}-${cIdx}`}
                  className={cn(
                    "h-8 rounded-md flex items-center justify-center font-bold text-xs transition-colors tnum",
                    isDiagonal && hasCount
                      ? "bg-mint/20 text-forest dark:text-mint border border-mint/40"
                      : !isDiagonal && hasCount
                        ? "bg-destructive/15 text-destructive border border-destructive/30"
                        : "bg-secondary/40 text-muted-foreground/40",
                  )}
                  title={`True: ${humanizeClassName(labels[rIdx] ?? "")} -> Pred: ${humanizeClassName(labels[cIdx] ?? "")} (${val})`}
                >
                  {val}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
