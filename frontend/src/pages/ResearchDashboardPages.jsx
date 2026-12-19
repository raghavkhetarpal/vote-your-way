import React, { useMemo, useState } from 'react'
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend
} from 'recharts'
import {
  BookOpen, Database, FileText, Layers, Cpu, Search, ShieldAlert, CheckCircle2, Info, Filter
} from 'lucide-react'
import { useDashboardData } from '../utils/useDashboardData.js'

function LoadingOrError({ loading, error }) {
  if (loading) return <div className="card p-6 text-sm text-[var(--color-muted)]">Loading Vote Your Way data…</div>
  if (error) return <div className="card p-6 text-sm text-red-600 dark:text-red-400">Unable to load dashboard data: {error}</div>
  return null
}

const PROVENANCE_LABELS = {
  ADJUDICATED_129_RESOLVED: 'Three-person adjudicated (resolved)',
  ADJUDICATED_129_UNRESOLVED: 'Three-person adjudicated (unresolved)',
  TARGETED_38_PERSON_X_RESOLVED: 'Targeted consistency review (resolved)',
  TARGETED_38_PERSON_X_UNRESOLVED: 'Targeted consistency review (unresolved)',
  SINGLE_ANNOTATOR_IN_RANDOM120: 'Single-annotator + independent reliability sample',
  SINGLE_ANNOTATOR_NOT_REVIEWED: 'Single-annotator',
}

function MetricCard({ label, value, sub }) {
  return (
    <div className="card p-4 space-y-1">
      <div className="text-xs uppercase tracking-wider text-[var(--color-muted)]">{label}</div>
      <div className="text-2xl font-bold text-[var(--color-text)]">{value}</div>
      {sub && <div className="text-xs text-[var(--color-muted)]">{sub}</div>}
    </div>
  )
}

export function OverviewPage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />
  const { project_metadata: meta, dataset_overview: ds, model_comparison: mc, retrieval_evaluation: ret } = data

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)]">{meta.project_name}</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">{meta.subtitle}</p>
      </div>

      <div className="card p-4 bg-[var(--color-bg)] border border-[var(--color-border)] text-xs text-[var(--color-muted)] flex items-start gap-2">
        <Info size={15} className="shrink-0 mt-0.5 text-[var(--color-accent)]" />
        <span>{meta.scope_note}</span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard label="Annotated Statements" value={ds.total_annotated_statements} sub="100 per manifesto × 8 manifestos" />
        <MetricCard label="Extracted Corpus Pledges" value={ds.total_extracted_corpus_promises} sub="Indexed for lexical retrieval" />
        <MetricCard label="Stage 1 BERT Macro-F1" value={mc.stages.stage1_pledge_id.bert.macro_f1} sub="8-fold LODO (n=775)" />
        <MetricCard label="Retrieval Judged Pairs" value={ret.total_pairs} sub={`Across ${ret.unique_queries} queries (0–3 scale)`} />
      </div>

      <div className="card p-5 space-y-3">
        <h2 className="text-base font-semibold text-[var(--color-text)] flex items-center gap-2">
          <Cpu size={16} /> Analysis Pipeline &amp; Key Findings
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] space-y-1">
            <div className="font-semibold text-[var(--color-text)]">Stage 1 · Pledge ID</div>
            <div className="text-[var(--color-muted)]">{mc.selected_research_architecture.stage1}</div>
            <div className="text-[var(--color-text)]">Acc {mc.stages.stage1_pledge_id.bert.accuracy} · F1 {mc.stages.stage1_pledge_id.bert.macro_f1}</div>
          </div>
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] space-y-1">
            <div className="font-semibold text-[var(--color-text)]">Stage 2 · Specificity (L2–L7)</div>
            <div className="text-[var(--color-muted)]">{mc.selected_research_architecture.stage2}</div>
            <div className="text-[var(--color-text)]">QWK {mc.stages.stage2_specificity.bert.qwk} · MAE {mc.stages.stage2_specificity.bert.ordinal_mae}</div>
          </div>
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] space-y-1">
            <div className="font-semibold text-[var(--color-text)]">Stage 3 · Policy Area (12)</div>
            <div className="text-[var(--color-muted)]">{mc.selected_research_architecture.stage3}</div>
            <div className="text-[var(--color-text)]">Acc {mc.stages.stage3_policy_area.tfidf_word_char.accuracy} · F1 {mc.stages.stage3_policy_area.tfidf_word_char.macro_f1}</div>
          </div>
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] space-y-1">
            <div className="font-semibold text-[var(--color-text)]">Retrieval (Separate)</div>
            <div className="text-[var(--color-muted)]">{mc.selected_research_architecture.retrieval}</div>
            <div className="text-[var(--color-text)]">BM25 ρ={ret.correlations.bm25_spearman_r} · TF-IDF ρ={ret.correlations.tfidf_spearman_r}</div>
          </div>
        </div>
      </div>

      <div className="card p-4 text-xs text-[var(--color-muted)] flex flex-wrap items-center justify-between gap-2">
        <span><strong className="text-[var(--color-text)]">Coverage:</strong> 8 Lok Sabha Manifestos (BJP &amp; INC, 2009–2024)</span>
        <span><strong className="text-[var(--color-text)]">Last Updated:</strong> {new Date(meta.generated_at_utc).toLocaleDateString()}</span>
      </div>
    </div>
  )
}

export function DatasetPage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />
  const { dataset_overview: ds, annotation_reliability: rel } = data

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><Database size={20} /> Dataset & Annotation Reliability</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">800-statement manifesto corpus composition, review history, task eligibility, and inter-annotator reliability.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <MetricCard label="Stage 1 Eligible" value={ds.task_eligibility.stage1_pledge_id.eligible_n} sub={`Excluded UNCERTAIN: ${ds.task_eligibility.stage1_pledge_id.excluded_uncertain_n}`} />
        <MetricCard label="Stage 2 Eligible" value={ds.task_eligibility.stage2_specificity.eligible_n} sub={`Excluded: ${ds.task_eligibility.stage2_specificity.excluded_non_pledge_or_s1_uncertain_n} non-pledge + ${ds.task_eligibility.stage2_specificity.excluded_s2_uncertain_n} UNCERTAIN`} />
        <MetricCard label="Stage 3 Eligible" value={ds.task_eligibility.stage3_policy_area.eligible_n} sub={`Excluded: ${ds.task_eligibility.stage3_policy_area.excluded_non_pledge_or_s1_uncertain_n} non-pledge + ${ds.task_eligibility.stage3_policy_area.excluded_s3_uncertain_n} UNCERTAIN`} />
      </div>

      <div className="card p-5 space-y-3">
        <h2 className="text-base font-semibold text-[var(--color-text)]">Annotation Provenance Breakdown (n = {ds.total_annotated_statements})</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-[var(--color-border)] text-[var(--color-muted)]">
                <th className="py-2 pr-4">Review Status</th>
                <th className="py-2 pr-4 text-right">Count</th>
                <th className="py-2 text-right">% of 800</th>
              </tr>
            </thead>
            <tbody>
              {ds.provenance_breakdown.map(row => (
                <tr key={row.provenance} className="border-b border-[var(--color-border)]/50">
                  <td className="py-2 pr-4 text-[var(--color-text)]">{PROVENANCE_LABELS[row.provenance] || row.provenance}</td>
                  <td className="py-2 pr-4 text-right font-semibold text-[var(--color-text)]">{row.count}</td>
                  <td className="py-2 text-right text-[var(--color-muted)]">{row.pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-[var(--color-muted)]">
          Total explicitly unresolved records (`is_unresolved = True`): <strong>{ds.unresolved_total}</strong> (32 from 129-case adjudication + 3 from 38-case targeted review).
        </p>
      </div>

      <div className="card p-5 space-y-3">
        <h2 className="text-base font-semibold text-[var(--color-text)]">Independent Inter-Annotator Reliability (n = {rel.sample_size} Random Sample)</h2>
        <p className="text-xs text-[var(--color-muted)]">{rel.sampling_design}</p>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)]">
            <div className="font-semibold text-[var(--color-text)]">Stage 1 · Pledge ID (n={rel.stage1.n})</div>
            <div className="text-[var(--color-muted)] mt-1">Raw Agreement: {rel.stage1.agree}/{rel.stage1.n} ({rel.stage1.raw_pct}%)</div>
            <div className="text-[var(--color-text)] font-semibold">Cohen's κ: {rel.stage1.cohen_kappa}</div>
          </div>
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)]">
            <div className="font-semibold text-[var(--color-text)]">Stage 2 · Specificity (n={rel.stage2.n})</div>
            <div className="text-[var(--color-muted)] mt-1">Raw Agreement: {rel.stage2.agree}/{rel.stage2.n} ({rel.stage2.raw_pct}%)</div>
            <div className="text-[var(--color-text)] font-semibold">Unweighted κ: {rel.stage2.cohen_kappa} · Quad κ: {rel.stage2.quadratic_weighted_kappa}</div>
          </div>
          <div className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)]">
            <div className="font-semibold text-[var(--color-text)]">Stage 3 · Policy Area (n={rel.stage3.n})</div>
            <div className="text-[var(--color-muted)] mt-1">Raw Agreement: {rel.stage3.agree}/{rel.stage3.n} ({rel.stage3.raw_pct}%)</div>
            <div className="text-[var(--color-text)] font-semibold">Cohen's κ: {rel.stage3.cohen_kappa}</div>
          </div>
        </div>
      </div>
    </div>
  )
}

export function CoveragePage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />
  const cov = data.manifesto_coverage

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><FileText size={20} /> Manifesto Coverage</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">Eight Lok Sabha manifestos (BJP and INC across 2009, 2014, 2019, and 2024).</p>
      </div>

      <div className="card p-5">
        <h2 className="text-base font-semibold text-[var(--color-text)] mb-3">Annotated Sample Composition by Manifesto (100 Statements Each)</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={cov}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
              <XAxis dataKey="document_id" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="pledge_count" name="PLEDGE" stackId="a" fill="#10b981" />
              <Bar dataKey="non_pledge_count" name="NON_PLEDGE" stackId="a" fill="#64748b" />
              <Bar dataKey="uncertain_count" name="UNCERTAIN" stackId="a" fill="#f59e0b" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card p-5 overflow-x-auto">
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--color-border)] text-[var(--color-muted)]">
              <th className="py-2 pr-3">Document</th>
              <th className="py-2 pr-3 text-right">Sampled</th>
              <th className="py-2 pr-3 text-right">PLEDGE</th>
              <th className="py-2 pr-3 text-right">NON_PLEDGE</th>
              <th className="py-2 pr-3 text-right">UNCERTAIN</th>
              <th className="py-2 pr-3 text-right">Stage 2 Eligible</th>
              <th className="py-2 pr-3 text-right">Stage 3 Eligible</th>
              <th className="py-2 text-right">Extracted Corpus</th>
            </tr>
          </thead>
          <tbody>
            {cov.map(r => (
              <tr key={r.document_id} className="border-b border-[var(--color-border)]/50">
                <td className="py-2 pr-3 font-semibold text-[var(--color-text)]">{r.document_id}</td>
                <td className="py-2 pr-3 text-right">{r.annotated_sample_n}</td>
                <td className="py-2 pr-3 text-right text-emerald-600 dark:text-emerald-400 font-semibold">{r.pledge_count}</td>
                <td className="py-2 pr-3 text-right">{r.non_pledge_count}</td>
                <td className="py-2 pr-3 text-right text-amber-600 dark:text-amber-400">{r.uncertain_count}</td>
                <td className="py-2 pr-3 text-right">{r.stage2_eligible_n}</td>
                <td className="py-2 pr-3 text-right">{r.stage3_eligible_n}</td>
                <td className="py-2 text-right text-[var(--color-muted)]">{r.extracted_corpus_promises}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function PledgeAnalysisPage() {
  const { data, loading, error } = useDashboardData()
  const [partyFilter, setPartyFilter] = useState('')
  const [labelFilter, setLabelFilter] = useState('')
  const [query, setQuery] = useState('')

  const filteredExamples = useMemo(() => {
    if (!data) return []
    return data.pledge_statistics.precomputed_examples.filter(ex => {
      if (partyFilter && ex.party !== partyFilter) return false
      if (labelFilter && ex.pledge_label !== labelFilter) return false
      if (query.trim() && !ex.text.toLowerCase().includes(query.trim().toLowerCase())) return false
      return true
    })
  }, [data, partyFilter, labelFilter, query])

  if (loading || error) return <LoadingOrError loading={loading} error={error} />

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><Layers size={20} /> Pledge Analysis & Static Examples</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">Canonical Stage 1, Stage 2 (L2–L7), and Stage 3 (12 policy area) distributions with precomputed static examples.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="card p-5">
          <h2 className="text-base font-semibold text-[var(--color-text)] mb-3">Specificity Distribution (463 Pledges)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.specificity_distribution}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="level" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Pledges" fill="#3b82f6" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-5">
          <h2 className="text-base font-semibold text-[var(--color-text)] mb-3">Policy Area Distribution (463 Pledges)</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.policy_area_distribution} layout="vertical" margin={{ left: 30 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="policy_area" width={160} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="count" name="Pledges" fill="#8b5cf6" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-[var(--color-text)] flex items-center gap-2"><Filter size={15} /> Manifesto Statement Examples ({filteredExamples.length} shown)</h2>
            <p className="text-xs text-[var(--color-muted)]">Filter annotated manifesto statements by party, commitment status, or keyword.</p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <input
              value={query}
              onChange={e => setQuery(e.target.value)}
              placeholder="Filter text..."
              className="px-2.5 py-1.5 rounded border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)]"
            />
            <select value={partyFilter} onChange={e => setPartyFilter(e.target.value)} className="px-2 py-1.5 rounded border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)]">
              <option value="">All Parties</option>
              <option value="BJP">BJP</option>
              <option value="INC">INC</option>
            </select>
            <select value={labelFilter} onChange={e => setLabelFilter(e.target.value)} className="px-2 py-1.5 rounded border border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)]">
              <option value="">All Stage 1 Labels</option>
              <option value="PLEDGE">PLEDGE</option>
              <option value="NON_PLEDGE">NON_PLEDGE</option>
            </select>
          </div>
        </div>

        <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
          {filteredExamples.slice(0, 30).map(ex => (
            <div key={ex.sample_id} className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] text-xs space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[var(--color-muted)]">
                <span className="font-semibold text-[var(--color-text)]">{ex.sample_id} · {ex.party} {ex.year}{ex.page ? ` p.${ex.page}` : ''}</span>
                <div className="flex flex-wrap gap-1.5">
                  <span className="px-2 py-0.5 rounded bg-emerald-100 dark:bg-emerald-900/30 text-emerald-700 dark:text-emerald-300 font-semibold">{ex.pledge_label}</span>
                  {ex.specificity_level && <span className="px-2 py-0.5 rounded bg-blue-100 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300">{ex.specificity_level}</span>}
                  {ex.policy_area && <span className="px-2 py-0.5 rounded bg-purple-100 dark:bg-purple-900/30 text-purple-700 dark:text-purple-300">{ex.policy_area}</span>}
                </div>
              </div>
              <p className="text-sm text-[var(--color-text)]">{ex.text}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export function ModelPerformancePage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />
  const { stages, evaluation_protocol } = data.model_comparison
  const s1 = stages.stage1_pledge_id
  const s2 = stages.stage2_specificity
  const s3 = stages.stage3_policy_area

  const chartRows = [
    { stage: 'Stage 1 (Macro-F1)', TFIDF: s1.tfidf.macro_f1, BERT: s1.bert.macro_f1 },
    { stage: 'Stage 2 (QWK)', TFIDF: s2.tfidf.qwk, BERT: s2.bert.qwk },
    { stage: 'Stage 2 (Macro-F1)', TFIDF: s2.tfidf.macro_f1, BERT: s2.bert.macro_f1 },
    { stage: 'Stage 3 (Macro-F1)', TFIDF: s3.tfidf_word_char.macro_f1, BERT: s3.bert.macro_f1 },
  ]

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><Cpu size={20} /> Model Performance (TF-IDF vs. BERT)</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">{evaluation_protocol}</p>
      </div>

      <div className="card p-5">
        <h2 className="text-base font-semibold text-[var(--color-text)] mb-3">Method 1 (TF-IDF) vs. Method 2 (bert-base-uncased)</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartRows}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
              <XAxis dataKey="stage" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="TFIDF" name="Method 1 (TF-IDF)" fill="#64748b" />
              <Bar dataKey="BERT" name="Method 2 (BERT)" fill="#10b981" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card p-5 overflow-x-auto">
        <h2 className="text-base font-semibold text-[var(--color-text)] mb-3">Summary Comparison, Error Complementarity & Cluster 95% CIs</h2>
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--color-border)] text-[var(--color-muted)]">
              <th className="py-2 pr-3">Task (n)</th>
              <th className="py-2 pr-3">Method 1 (TF-IDF)</th>
              <th className="py-2 pr-3">Method 2 (BERT)</th>
              <th className="py-2 pr-3">Complementarity (Both / BERT / TF-IDF / Err)</th>
              <th className="py-2 pr-3">Cluster 95% CI (BERT − TF-IDF)</th>
              <th className="py-2">Selected</th>
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-[var(--color-border)]/50">
              <td className="py-2 pr-3 font-semibold">Stage 1 · Pledge ID ({s1.eligible_n})</td>
              <td className="py-2 pr-3">Acc {s1.tfidf.accuracy} · F1 {s1.tfidf.macro_f1}</td>
              <td className="py-2 pr-3 font-semibold">Acc {s1.bert.accuracy} · F1 {s1.bert.macro_f1}</td>
              <td className="py-2 pr-3">{s1.complementarity.both_correct} / {s1.complementarity.bert_only_correct} / {s1.complementarity.tfidf_only_correct} / {s1.complementarity.both_wrong}</td>
              <td className="py-2 pr-3">F1 Δ {s1.uncertainty.macro_f1_delta_bert_minus_tfidf.observed_delta_m2_minus_m1} {JSON.stringify(s1.uncertainty.macro_f1_delta_bert_minus_tfidf.cluster_bootstrap_95ci)}</td>
              <td className="py-2 font-semibold text-emerald-600 dark:text-emerald-400">{s1.selected}</td>
            </tr>
            <tr className="border-b border-[var(--color-border)]/50">
              <td className="py-2 pr-3 font-semibold">Stage 2 · Specificity ({s2.eligible_n})</td>
              <td className="py-2 pr-3">QWK {s2.tfidf.qwk} · MAE {s2.tfidf.ordinal_mae}</td>
              <td className="py-2 pr-3 font-semibold">QWK {s2.bert.qwk} · MAE {s2.bert.ordinal_mae}</td>
              <td className="py-2 pr-3">{s2.complementarity.both_correct} / {s2.complementarity.bert_only_correct} / {s2.complementarity.tfidf_only_correct} / {s2.complementarity.both_wrong}</td>
              <td className="py-2 pr-3">QWK Δ {s2.uncertainty.qwk_delta_bert_minus_tfidf.observed_delta_m2_minus_m1} {JSON.stringify(s2.uncertainty.qwk_delta_bert_minus_tfidf.cluster_bootstrap_95ci)}</td>
              <td className="py-2 font-semibold text-emerald-600 dark:text-emerald-400">{s2.selected}</td>
            </tr>
            <tr>
              <td className="py-2 pr-3 font-semibold">Stage 3 · Policy Area ({s3.eligible_n})</td>
              <td className="py-2 pr-3 font-semibold">Acc {s3.tfidf_word_char.accuracy} · F1 {s3.tfidf_word_char.macro_f1}</td>
              <td className="py-2 pr-3">Acc {s3.bert.accuracy} · F1 {s3.bert.macro_f1}</td>
              <td className="py-2 pr-3">{s3.complementarity.both_correct} / {s3.complementarity.bert_only_correct} / {s3.complementarity.tfidf_only_correct} / {s3.complementarity.both_wrong}</td>
              <td className="py-2 pr-3">F1 Δ {s3.uncertainty.macro_f1_delta_bert_minus_tfidf.observed_delta_m2_minus_m1} {JSON.stringify(s3.uncertainty.macro_f1_delta_bert_minus_tfidf.cluster_bootstrap_95ci)}</td>
              <td className="py-2 font-semibold text-blue-600 dark:text-blue-400">{s3.selected}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function RetrievalEvalPage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />
  const ret = data.retrieval_evaluation

  const strataRows = Object.entries(ret.stratum_summary).map(([k, v]) => ({ stratum: k, ...v }))

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><Search size={20} /> Retrieval Evaluation (80 Judged Pairs)</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">Human graded relevance evaluation (0–3) across {ret.unique_queries} queries.</p>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <MetricCard label="0 — Not Relevant" value={ret.relevance_distribution['0']} sub="55.0%" />
        <MetricCard label="1 — Weakly Related" value={ret.relevance_distribution['1']} sub="37.5%" />
        <MetricCard label="2 — Relevant" value={ret.relevance_distribution['2']} sub="6.25%" />
        <MetricCard label="3 — Highly Relevant" value={ret.relevance_distribution['3']} sub="1.25%" />
      </div>

      <div className="card p-5 overflow-x-auto space-y-3">
        <h2 className="text-base font-semibold text-[var(--color-text)]">Results by Sampling Category (pair_stratum)</h2>
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--color-border)] text-[var(--color-muted)]">
              <th className="py-2 pr-3">Stratum</th>
              <th className="py-2 pr-3 text-right">n</th>
              <th className="py-2 pr-3 text-right">Relevant (&ge;2)</th>
              <th className="py-2 pr-3 text-right">Mean Rel</th>
              <th className="py-2 pr-3 text-right">TF-IDF Mean</th>
              <th className="py-2 text-right">BM25 Mean</th>
            </tr>
          </thead>
          <tbody>
            {strataRows.map(s => (
              <tr key={s.stratum} className="border-b border-[var(--color-border)]/50">
                <td className="py-2 pr-3 font-mono">{s.stratum}</td>
                <td className="py-2 pr-3 text-right">{s.count}</td>
                <td className="py-2 pr-3 text-right font-semibold">{s.relevant_ge2_count} ({(s.relevant_ge2_rate * 100).toFixed(1)}%)</td>
                <td className="py-2 pr-3 text-right">{s.mean_relevance}</td>
                <td className="py-2 pr-3 text-right">{s.tfidf_cosine_mean}</td>
                <td className="py-2 text-right">{s.bm25_mean}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-xs text-[var(--color-muted)]">{ret.judged_pool_note}</p>
      </div>

      <div className="card p-5 space-y-3">
        <h2 className="text-base font-semibold text-[var(--color-text)]">Representative Lexical False Positives (tfidf_top scored &le; 1)</h2>
        <div className="space-y-2">
          {ret.top_lexical_false_positives.map(fp => (
            <div key={fp.pair_id} className="p-3 rounded bg-[var(--color-bg)] border border-[var(--color-border)] text-xs space-y-1">
              <div className="flex justify-between text-[var(--color-muted)]">
                <span className="font-mono font-semibold text-[var(--color-text)]">{fp.pair_id}</span>
                <span>TF-IDF sim: {fp.tfidf_cosine_sim} · Human score: {fp.human_relevance}</span>
              </div>
              <div><strong>Q:</strong> {fp.query_text}</div>
              <div><strong>C:</strong> {fp.candidate_text}</div>
              <div className="text-[var(--color-muted)] italic">Rationale: {fp.reviewer_rationale}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export function MethodologyPage() {
  const { data, loading, error } = useDashboardData()
  if (loading || error) return <LoadingOrError loading={loading} error={error} />

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-[var(--color-text)] flex items-center gap-2"><BookOpen size={20} /> Methodology & Documented Limitations</h1>
        <p className="text-sm text-[var(--color-muted)] mt-1">Research foundations, static delivery workflow, and known limitations.</p>
      </div>

      <div className="card p-5 space-y-2 text-xs text-[var(--color-muted)]">
        <h2 className="text-base font-semibold text-[var(--color-text)]">Theoretical Foundations</h2>
        <ul className="list-disc pl-5 space-y-1.5">
          <li><strong>Subramanian, Cohn & Baldwin (2019)</strong> — <em>Deep Ordinal Regression for Pledge Specificity Prediction</em> (DOI: <code>10.18653/v1/D19-1182</code>): L2–L7 specificity taxonomy after Stage 1 filtering.</li>
          <li><strong>Fornaciari et al. (2021)</strong> — <em>“We will Reduce Taxes” – Identifying Election Pledges with Language Models</em> (DOI: <code>10.18653/v1/2021.findings-acl.301</code>): binary pledge identification & TF-IDF linear baselines.</li>
          <li><strong>Chen et al. (2025)</strong> — <em>PledgeTracker</em> (DOI: <code>10.18653/v1/2025.emnlp-demos.64</code>): TF-IDF pledge matching, passage provenance, and attribute extraction.</li>
        </ul>
      </div>

      <div className="card p-5 space-y-2 text-xs text-[var(--color-muted)]">
        <h2 className="text-base font-semibold text-[var(--color-text)] flex items-center gap-2"><ShieldAlert size={16} /> Documented Limitations</h2>
        <ul className="list-disc pl-5 space-y-1.5">
          {data.research_limitations.map((lim, i) => <li key={i}>{lim}</li>)}
        </ul>
      </div>

      <div className="card p-5 space-y-2 text-xs text-[var(--color-muted)]">
        <h2 className="text-base font-semibold text-[var(--color-text)] flex items-center gap-2"><CheckCircle2 size={16} /> Three-Stage Analysis Framework</h2>
        <ol className="list-decimal pl-5 space-y-1.5">
          <li><strong className="text-[var(--color-text)]">Pledge Identification:</strong> Distinguishes actionable political commitments from past achievements, criticisms, or general descriptions.</li>
          <li><strong className="text-[var(--color-text)]">Pledge Specificity (L2–L7):</strong> Measures how concrete a commitment is, ranging from broad rhetorical values (L2) to detailed implementation plans (L7).</li>
          <li><strong className="text-[var(--color-text)]">Policy Area Classification:</strong> Groups identified pledges into 12 policy domains such as Economy, Healthcare, Education, and Agriculture.</li>
        </ol>
      </div>
    </div>
  )
}
