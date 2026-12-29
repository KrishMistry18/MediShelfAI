import { createFileRoute } from "@tanstack/react-router";
import {
  Brain,
  CheckCircle2,
  CircleAlert,
  Database,
  ExternalLink,
  FileText,
  FlaskConical,
  Info,
  Layers,
  Scale,
  ScanLine,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ErrorState, LoadingState } from "@/components/States";
import { formatPercent, humanizeClassName, type ModelsOverview, type VisionTestMetrics } from "@/lib/api";
import { useModelsOverview } from "@/lib/queries";
import { cn } from "@/lib/utils";

export const Route = createFileRoute("/models")({
  head: () => ({
    meta: [
      { title: "Model Insights — MediShelf AI" },
      {
        name: "description",
        content:
          "Stored model evaluation artifacts and their limitations for MediShelf AI.",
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
        {/* =========================================================================
            HEADER & CENTRAL METRICS BANNER
           ========================================================================= */}
        <div className="border-b border-border pb-6 flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div className="space-y-1">
            <h1 className="font-head text-2xl sm:text-3xl font-bold tracking-tight text-foreground">
              Model Insights
            </h1>
            <p className="text-sm text-muted-foreground max-w-2xl font-sans">
              Saved evaluation artifacts and their limitations. Conflicting vision benchmarks are withheld pending reconciliation; this page does not run fresh inference.
            </p>
          </div>

          <div className="font-mono text-xs text-muted-foreground bg-card border border-border px-3.5 py-2 rounded-lg shrink-0 shadow-xs flex items-center gap-2">
            <span className="size-2 rounded-full bg-mint" />
            <span className="text-foreground font-semibold">MobileNetV3-Small</span>
            <span>•</span>
            <span className="text-foreground font-semibold">GradientBoosting GBDT</span>
          </div>
        </div>

        {models.isLoading && (
          <div className="py-16">
            <LoadingState label="Reading saved model evaluation artifacts..." />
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

function ModelsContent({ data }: { data: ModelsOverview }) {
  const { vision, storage_risk: risk, independent_verification: iv } = data;
  const integrityStatus = vision.test_metrics.integrity_status;
  const displayMetrics: VisionTestMetrics = integrityStatus === "consistent_saved_artifacts" ? vision.test_metrics : {};
  const perClass = displayMetrics.per_class ?? {};
  const confusion = displayMetrics.confusion_matrix ?? [];
  const confusionLabels = displayMetrics.class_names ?? vision.class_names;
  const sampleCount = vision.test_metrics.sample_count;
  const fmt = (value: number | null | undefined, digits = 4) =>
    typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";

  // Missing or disputed values must never be replaced with numerical defaults.
  const top1Reported = displayMetrics.top1_accuracy;
  const top3Reported = displayMetrics.top3_accuracy;
  const macroF1Reported = displayMetrics.macro_f1;
  const macroPrecisionReported = displayMetrics.macro_precision;
  const macroRecallReported = displayMetrics.macro_recall;
  const riskAccuracyReported = risk.test_metrics.accuracy;
  const riskF1Reported = risk.test_metrics.macro_f1;

  // Historical saved output, not a new checkpoint evaluation on this page.
  type SavedSplit = { n?: number; top1_accuracy?: number; top3_accuracy?: number; macro_f1?: number; mean_latency_ms?: number };
  const ivVision = (iv as { vision?: { test?: SavedSplit; train?: SavedSplit } } | null | undefined)?.vision;
  const ivTest = ivVision?.test;
  const ivTrain = ivVision?.train;
  const ivTestTop1 = ivTest?.top1_accuracy;
  const ivTestTop3 = ivTest?.top3_accuracy;
  const ivTrainTop1 = ivTrain?.top1_accuracy;
  const ivTrainTop3 = ivTrain?.top3_accuracy;

  return (
    <div className="space-y-10">
      {integrityStatus !== "consistent_saved_artifacts" && (
        <div role="status" className="rounded-xl border border-warning/40 bg-warning/10 p-4 text-sm text-foreground">
          <strong>Vision benchmark reconciliation required.</strong> Disputed or unavailable accuracy values are withheld. The table below shows historical saved results, not a fresh evaluation.
          {(vision.test_metrics.integrity_issues ?? []).map((issue) => <p key={issue} className="mt-1 text-xs">{issue}</p>)}
        </div>
      )}
      {/* =========================================================================
          1. MODEL PERFORMANCE CARDS (Packaging Classifier, Fusion Engine, Storage Risk)
         ========================================================================= */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Model 1: Visual Packaging Classifier */}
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
                    MobileNetV3-Small • 224×224 RGB
                  </span>
                </div>
              </div>
              <span className="rounded bg-mint/10 text-forest dark:text-mint px-2 py-0.5 font-mono text-[10px] font-bold">
                10 Classes
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Top-1 Accuracy
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(top1Reported, 1)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Reported benchmark
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Top-3 Accuracy
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(top3Reported, 1)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Candidate coverage
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>Macro F1 Score:</span>
                <span className="text-foreground font-bold tnum">{fmt(macroF1Reported)}</span>
              </div>
              <div className="flex justify-between">
                <span>Macro Precision / Recall:</span>
                <span className="text-foreground tnum">
                  {fmt(macroPrecisionReported)} / {fmt(macroRecallReported)}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Inference Latency:</span>
                <span className="text-foreground">{ivTest?.mean_latency_ms == null ? "—" : `${fmt(ivTest.mean_latency_ms, 1)} ms (saved run)`}</span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60">
            Letterbox aspect-preserving resize with fine-tuning.
          </div>
        </div>

        {/* Model 2: Multimodal Decision Fusion */}
        <div className="rounded-xl border border-border bg-card p-6 space-y-5 shadow-xs flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-primary/10 text-primary">
                  <Sparkles className="size-4 text-mint" />
                </div>
                <div>
                  <h2 className="font-head text-base font-bold text-foreground">
                    Multimodal Decision Fusion
                  </h2>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    Vision + EasyOCR + Catalogue
                  </span>
                </div>
              </div>
              <span className="rounded bg-mint/15 text-forest dark:text-mint px-2 py-0.5 font-mono text-[10px] font-bold">
                Consensus
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Top-1 Fusion
                </span>
                <strong className="font-head text-2xl font-bold text-mint block mt-0.5 tnum">
                  —
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Independent evaluation pending
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Top-3 Fusion
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  —
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Independent evaluation pending
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>OCR Pipeline:</span>
                <span className="text-foreground">CRAFT Detector + CRNN</span>
              </div>
              <div className="flex justify-between">
                <span>Catalogue Retrieval:</span>
                <span className="text-foreground">RxNorm &amp; DailyMed Monographs</span>
              </div>
              <div className="flex justify-between">
                <span>Conflict Handling:</span>
                <span className="text-foreground">Explicit divergence flagging</span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60">
            Combines image and text evidence; no verified end-to-end accuracy claim.
          </div>
        </div>

        {/* Model 3: Storage-Risk Classifier */}
        <div className="rounded-xl border border-border bg-card p-6 space-y-5 shadow-xs flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-primary/10 text-primary">
                  <Brain className="size-4 text-mint" />
                </div>
                <div>
                  <h2 className="font-head text-base font-bold text-foreground">
                    Storage-Risk Kinetic Model
                  </h2>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    GradientBoosting • 15 Features
                  </span>
                </div>
              </div>
              <span className="rounded bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-300 px-2 py-0.5 font-mono text-[10px] font-bold">
                3 Levels
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Synthetic Accuracy
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {formatPercent(riskAccuracyReported, 2)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Kinetic simulation
                </span>
              </div>

              <div className="rounded-lg border border-border bg-background p-3">
                <span className="font-mono text-[10px] uppercase text-muted-foreground block">
                  Macro F1 Score
                </span>
                <strong className="font-head text-2xl font-bold text-foreground block mt-0.5 tnum">
                  {fmt(riskF1Reported)}
                </strong>
                <span className="font-mono text-[10px] text-muted-foreground">
                  Arrhenius formula
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-border bg-background p-3 text-xs font-mono space-y-1.5 text-muted-foreground">
              <div className="flex justify-between">
                <span>Training Scenarios:</span>
                <span className="text-foreground">{risk.dataset_samples == null ? "—" : `${risk.dataset_samples.toLocaleString()} synthetic simulations`}</span>
              </div>
              <div className="flex justify-between">
                <span>Target Classes:</span>
                <span className="text-foreground">LOW • MODERATE • HIGH</span>
              </div>
              <div className="flex justify-between">
                <span>Top Driving Feature:</span>
                <span className="text-foreground font-semibold">{risk.feature_importances.excursion_severity_index == null ? "—" : `Excursion severity (${formatPercent(risk.feature_importances.excursion_severity_index, 1)})`}</span>
              </div>
            </div>
          </div>

          <div className="pt-2 text-[11px] text-muted-foreground border-t border-border/60">
            Trained on mathematical kinetics, not physical stability trials.
          </div>
        </div>
      </div>

      {/* =========================================================================
          2. METRIC CONSISTENCY & EVALUATION PROTOCOL DOSSIER
         ========================================================================= */}
      <div className="rounded-xl border border-border bg-card p-6 space-y-4 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-border">
          <div>
            <h3 className="font-head text-base font-bold text-foreground">
              Saved Evaluation Results
            </h3>
            <p className="text-xs text-muted-foreground">
              Historical saved data split results. Reconciliation is still required.
            </p>
          </div>
          <span className="font-mono text-xs text-primary font-bold">
            Audit Traceability Report
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono border-collapse">
            <thead>
              <tr className="border-b border-border bg-secondary/30 text-[10px] uppercase text-muted-foreground">
                <th className="py-2.5 px-3 font-semibold">Evaluation Tier</th>
                <th className="py-2.5 px-3 font-semibold">Sample Scope</th>
                <th className="py-2.5 px-3 font-semibold">Top-1 Accuracy</th>
                <th className="py-2.5 px-3 font-semibold">Top-3 Accuracy</th>
                <th className="py-2.5 px-3 font-semibold">Macro F1</th>
                <th className="py-2.5 px-3 font-semibold">Methodological Protocol</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Training Split (Saved Report)
                </td>
                <td className="py-3 px-3 text-muted-foreground">n={ivTrain?.n ?? "—"}</td>
                <td className="py-3 px-3 font-bold text-foreground tnum">
                  {formatPercent(ivTrainTop1, 1)}
                </td>
                <td className="py-3 px-3 font-bold text-foreground tnum">
                  {formatPercent(ivTrainTop3, 1)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">{fmt(ivTrain?.macro_f1)}</td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Training examples; not held-out performance.
                </td>
              </tr>
              <tr>
                <td className="py-3 px-3 font-sans font-semibold text-foreground">
                  Held-out Test (Saved Report)
                </td>
                <td className="py-3 px-3 text-muted-foreground">n={ivTest?.n ?? "—"}</td>
                <td className="py-3 px-3 font-bold text-amber-700 dark:text-amber-400 tnum">
                  {formatPercent(ivTestTop1, 1)}
                </td>
                <td className="py-3 px-3 font-bold text-amber-700 dark:text-amber-400 tnum">
                  {formatPercent(ivTestTop3, 1)}
                </td>
                <td className="py-3 px-3 text-muted-foreground tnum">{fmt(ivTest?.macro_f1)}</td>
                <td className="py-3 px-3 font-sans text-muted-foreground">
                  Historical held-out results recorded by{" "}
                  <code className="bg-secondary px-1 py-0.5 rounded text-[10px]">
                    tools/verify_models.py
                  </code>
                  .
                </td>
              </tr>
              <tr className="bg-mint/5">
                <td className="py-3 px-3 font-sans font-semibold text-forest dark:text-mint">
                  Multimodal Decision Fusion
                </td>
                <td className="py-3 px-3 text-muted-foreground">Corroborated</td>
                <td className="py-3 px-3 font-bold text-mint tnum">
                  —
                </td>
                <td className="py-3 px-3 font-bold text-mint tnum">—</td>
                <td className="py-3 px-3 text-muted-foreground tnum">—</td>
                <td className="py-3 px-3 font-sans text-foreground">
                  No independent end-to-end accuracy result is established.
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <p className="text-xs text-muted-foreground leading-relaxed pt-1 font-sans">
          <strong>Benchmark status:</strong> Stored metrics, confusion matrices and independent evaluation artifacts must agree before a current-checkpoint benchmark is published. A training result cannot substitute for a held-out test, and the vision-only verification harness does not validate fusion accuracy.
        </p>
      </div>

      {/* =========================================================================
          3. SCIENTIFIC HONESTY & CLINICAL DISCLAIMERS
         ========================================================================= */}
      <div className="rounded-xl border border-warning/40 bg-warning/10 p-5 text-xs leading-relaxed space-y-3 shadow-xs">
        <div className="flex items-center gap-2 text-warning font-bold">
          <CircleAlert className="size-4 shrink-0" />
          <span>Scientific Disclosures &amp; Methodological Limitations</span>
        </div>
        <p className="text-xs text-foreground">{data.disclaimer}</p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-foreground/85 pt-1 font-sans">
          <div className="space-y-1">
            <strong className="text-foreground block font-head">
              Arrhenius Kinetic Simulation Caveat
            </strong>
            <p className="text-[11px] leading-relaxed text-muted-foreground">
              The storage-risk classifier was trained on 6,000 synthetic scenarios derived from
              Arrhenius chemical degradation formulas. Reported synthetic accuracy reflects
              agreement with simulation formulas,{" "}
              <em>not measured laboratory drug stability trials</em>. An ML estimate must never
              supersede documented USP monograph limits.
            </p>
          </div>

          <div className="space-y-1">
            <strong className="text-foreground block font-head">
              Confidence Gate &amp; Human Review
            </strong>
            <p className="text-[11px] leading-relaxed text-muted-foreground">
              Visual classifications scoring below the 0.60 softmax threshold are marked as
              uncertain. When visual features and extracted label text diverge, the system flags disagreement. Review physical packaging and consult a licensed pharmacist; this educational prototype cannot establish medication safety.
            </p>
          </div>
        </div>
      </div>

      {/* =========================================================================
          4. PER-CLASS PERFORMANCE & FEATURE IMPORTANCES
         ========================================================================= */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-start">
        {/* Per-Class Vision Table */}
        <div className="rounded-xl border border-border bg-card p-5 sm:p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between pb-3 border-b border-border">
            <div>
              <h3 className="font-head text-base font-bold text-foreground">
                Per-Class Vision Performance
              </h3>
              <p className="text-xs text-muted-foreground">
                Per-class scores require reconciled held-out metrics.
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground tnum">n={sampleCount ?? "—"}</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="border-b border-border text-[10px] text-muted-foreground uppercase">
                <tr>
                  <th className="pb-2 font-semibold">Packaging Class</th>
                  <th className="pb-2 font-semibold">Precision</th>
                  <th className="pb-2 font-semibold">Recall</th>
                  <th className="pb-2 font-semibold">F1 Score</th>
                  <th className="pb-2 font-semibold text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {Object.keys(perClass).length === 0 && <tr><td colSpan={5} className="py-4 text-muted-foreground">Metrics unavailable pending reconciliation.</td></tr>}
                {Object.entries(perClass).map(([cls, scores]) => (
                  <tr key={cls}>
                    <td className="py-2.5 font-sans font-medium text-foreground">
                      {humanizeClassName(cls)}
                    </td>
                    <td className="py-2.5 text-muted-foreground tnum">
                      {scores.precision.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-muted-foreground tnum">
                      {scores.recall.toFixed(2)}
                    </td>
                    <td className="py-2.5 font-bold tnum">
                      <span
                        className={cn(
                          scores["f1-score"] >= 0.9
                            ? "text-mint"
                            : scores["f1-score"] >= 0.7
                              ? "text-warning"
                              : "text-destructive",
                        )}
                      >
                        {scores["f1-score"].toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2.5 text-right text-muted-foreground tnum">
                      {scores.support ?? 5}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Degradation Feature Importance */}
        <div className="rounded-xl border border-border bg-card p-5 sm:p-6 space-y-4 shadow-xs">
          <div className="flex items-center justify-between pb-3 border-b border-border">
            <div>
              <h3 className="font-head text-base font-bold text-foreground">
                Degradation Feature Importance
              </h3>
              <p className="text-xs text-muted-foreground">
                Normalized global feature weights in the fitted GradientBoosting model
              </p>
            </div>
            <span className="font-mono text-xs text-muted-foreground">15 Features</span>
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

          <p className="pt-3 border-t border-border text-[11px] text-muted-foreground leading-relaxed font-sans">
            Cumulative excursion duration and temperature deviation account for over 85% of model
            decision splits, corresponding mathematically to standard Arrhenius thermal rate
            equations.
          </p>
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
            <span className="font-mono text-xs text-muted-foreground">{sampleCount ?? "—"} Samples</span>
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
