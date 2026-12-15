import React, { useState } from 'react';
import {
  ClaimDetail,
  Detection,
  LineItem
} from '../types';
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  FileCheck2,
  Sliders,
  DollarSign,
  Layers,
  Wrench,
  Clock,
  MapPin,
  CheckCircle,
  XCircle,
  AlertOctagon,
  History,
  FileText,
  HelpCircle,
  TrendingUp,
  Cpu,
  Car,
  Camera,
  Flame,
  LayoutGrid
} from 'lucide-react';

interface ClaimDetailViewProps {
  claim: ClaimDetail;
  onDecision: (decision: {
    action: string;
    adjuster_notes: string;
    adjusted_cost?: number;
    adjusted_severity?: string;
  }) => Promise<void>;
  onOpenAudit: () => void;
  isSubmittingDecision: boolean;
}

export const ClaimDetailView: React.FC<ClaimDetailViewProps> = ({
  claim,
  onDecision,
  onOpenAudit,
  isSubmittingDecision,
}) => {
  // Visual Inspection Tab: 'original' | 'boxes' | 'gradcam' | 'combined'
  const [activeVisualTab, setActiveVisualTab] = useState<'boxes' | 'gradcam' | 'combined' | 'original'>('combined');
  const [gradcamAlpha, setGradcamAlpha] = useState<number>(0.55);

  // Decision state
  const [notes, setNotes] = useState<string>('');
  const [selectedAction, setSelectedAction] = useState<string>('APPROVE');
  const [overrideCost, setOverrideCost] = useState<string>(
    claim.adjusted_repair_cost ? claim.adjusted_repair_cost.toString() : claim.estimated_repair_cost.toString()
  );
  const [showOverrideModal, setShowOverrideModal] = useState<boolean>(false);

  // Which image to display based on active tab
  const getDisplayImage = () => {
    switch (activeVisualTab) {
      case 'original':
        return claim.original_image;
      case 'boxes':
        return claim.boxed_overlay_image;
      case 'gradcam':
        return claim.gradcam_overlay_image;
      case 'combined':
      default:
        return claim.combined_overlay_image || claim.boxed_overlay_image || claim.original_image;
    }
  };

  const handleDecisionSubmit = async (action: string) => {
    const finalNotes = notes.trim() || `Adjuster action: ${action} confirmed during desk audit review.`;
    const numOverride = parseFloat(overrideCost);
    await onDecision({
      action,
      adjuster_notes: finalNotes,
      adjusted_cost: !isNaN(numOverride) && numOverride !== claim.estimated_repair_cost ? numOverride : undefined,
    });
    setNotes('');
  };

  const lossRatioPercent = Math.round(claim.loss_ratio * 100);

  return (
    <div className="bg-slate-900 rounded-xl border border-slate-800 p-5 shadow-xl flex flex-col space-y-5">
      {/* 1. Header Banner */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between pb-4 border-b border-slate-800 gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="font-mono text-xl font-extrabold text-white tracking-wide">
              {claim.claim_number}
            </span>
            <span className="text-xs px-2.5 py-1 rounded font-semibold bg-slate-800 text-slate-300 border border-slate-700">
              Policy: {claim.policy_number}
            </span>
            {claim.is_total_loss && (
              <span className="text-xs px-2.5 py-1 rounded font-bold bg-rose-950 text-rose-400 border border-rose-800 animate-bounce">
                TOTAL LOSS CANDIDATE ({lossRatioPercent}% of Value)
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400 mt-1.5">
            <span>Claimant: <strong className="text-slate-200">{claim.policyholder_name}</strong> ({claim.driver_age} yrs)</span>
            <span>•</span>
            <span>Vehicle: <strong className="text-slate-200">{claim.vehicle_year} {claim.vehicle_make} {claim.vehicle_model}</strong> ({claim.vehicle_type})</span>
            <span>•</span>
            <span>Market Value: <strong className="text-slate-200">${claim.vehicle_market_value.toLocaleString()}</strong></span>
            <span>•</span>
            <span>Location: <strong className="text-slate-200">{claim.incident_location}</strong></span>
          </div>
        </div>

        {/* Action button to open full compliance audit log */}
        <div className="flex items-center gap-2">
          <button
            onClick={onOpenAudit}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium border border-slate-700 transition"
          >
            <History className="w-3.5 h-3.5 text-cyan-400" />
            <span>Audit Trail</span>
          </button>
        </div>
      </div>

      {/* 2. Main Two-Column Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left Column: Computer Vision & Grad-CAM Visualizer (7 cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-slate-950 rounded-xl border border-slate-800 overflow-hidden shadow-inner">
            {/* View Mode Tabs */}
            <div className="flex flex-wrap items-center justify-between bg-slate-900/90 px-4 py-2.5 border-b border-slate-800 gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs text-slate-400 font-semibold mr-1 flex items-center gap-1">
                  <Layers className="w-3.5 h-3.5 text-cyan-400" /> Layer:
                </span>
                {[
                  { id: 'combined', label: '1. Multi-Layer HUD', icon: Cpu },
                  { id: 'gradcam', label: '2. Grad-CAM Heatmap', icon: Flame },
                  { id: 'boxes', label: '3. Graphic / Schematic Map', icon: LayoutGrid },
                  { id: 'original', label: '4. Original Car Photo', icon: Camera },
                ].map((tab) => {
                  const Icon = tab.icon;
                  const isActive = activeVisualTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      onClick={() => setActiveVisualTab(tab.id as any)}
                      className={`flex items-center gap-1 px-2.5 py-1 text-xs rounded-md font-medium transition ${
                        isActive
                          ? 'bg-cyan-600 text-white shadow-sm ring-1 ring-cyan-400'
                          : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
                      }`}
                    >
                      <Icon className="w-3 h-3" />
                      <span>{tab.label}</span>
                    </button>
                  );
                })}
              </div>

              {/* Opacity control for Grad-CAM */}
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <Sliders className="w-3.5 h-3.5 text-amber-400" />
                <span>Alpha: {Math.round(gradcamAlpha * 100)}%</span>
              </div>
            </div>

            {/* Visual Canvas Display */}
            <div className="relative bg-slate-950 flex items-center justify-center min-h-[360px] p-2">
              {getDisplayImage() ? (
                <img
                  src={getDisplayImage()!}
                  alt="Claim Vehicle Assessment"
                  className="max-h-[420px] w-auto object-contain rounded-lg shadow-md"
                />
              ) : (
                <div className="text-slate-500 text-sm py-16">No visual feed available</div>
              )}

              {/* Dynamic HUD Tag overlay in top corner */}
              <div className="absolute top-4 left-4 bg-slate-950/85 backdrop-blur border border-slate-800 rounded-lg p-2.5 text-xs shadow-lg space-y-1 max-w-[300px]">
                {activeVisualTab === 'original' ? (
                  <>
                    <div className="flex items-center gap-1.5 text-emerald-400 font-mono font-bold">
                      <Camera className="w-3.5 h-3.5" />
                      <span>Original Car Photo</span>
                    </div>
                    <div className="text-slate-200">
                      Vehicle: <strong className="text-white">{claim.vehicle_year} {claim.vehicle_make} {claim.vehicle_model}</strong>
                    </div>
                    <div className="text-slate-400 text-[11px]">
                      Authentic intake photograph showing actual collision damage
                    </div>
                  </>
                ) : activeVisualTab === 'boxes' ? (
                  <>
                    <div className="flex items-center gap-1.5 text-blue-400 font-mono font-bold">
                      <LayoutGrid className="w-3.5 h-3.5" />
                      <span>Graphic / Schematic Damage Map</span>
                    </div>
                    <div className="text-slate-200">
                      Structure: <strong className="text-white">{claim.vehicle_type} 2D Blueprint</strong>
                    </div>
                    <div className="text-slate-400 text-[11px]">
                      Standardized schematic with localized part damage markings
                    </div>
                  </>
                ) : activeVisualTab === 'gradcam' ? (
                  <>
                    <div className="flex items-center gap-1.5 text-amber-400 font-mono font-bold">
                      <Flame className="w-3.5 h-3.5" />
                      <span>Grad-CAM Activation Heatmap</span>
                    </div>
                    <div className="text-slate-200">
                      Attention Target: <strong className="text-white">{claim.primary_damaged_part}</strong>
                    </div>
                    <div className="text-slate-400 text-[11px]">
                      ConvNet Layer 4 backpropagation thermal gradient
                    </div>
                  </>
                ) : (
                  <>
                    <div className="flex items-center gap-1.5 text-cyan-400 font-mono font-bold">
                      <Cpu className="w-3.5 h-3.5" />
                      <span>Multi-Layer AI HUD Fusion</span>
                    </div>
                    <div className="text-slate-200">
                      Target Part: <strong className="text-white">{claim.primary_damaged_part}</strong>
                    </div>
                    <div className="text-slate-300">
                      Predicted Severity:{' '}
                      <span
                        className={`font-semibold capitalize ${
                          claim.overall_severity === 'severe'
                            ? 'text-rose-400'
                            : claim.overall_severity === 'moderate'
                            ? 'text-amber-400'
                            : 'text-emerald-400'
                        }`}
                      >
                        {claim.overall_severity}
                      </span>{' '}
                      ({Math.round(claim.severity_confidence * 100)}% confidence)
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* 4-Panel Interactive Thumbnail Gallery Strip */}
            <div className="grid grid-cols-4 gap-2 px-3 py-2 bg-slate-900/90 border-t border-slate-800">
              {[
                {
                  id: 'combined',
                  label: 'Multi-Layer HUD',
                  desc: 'Combined AI Fusion',
                  img: claim.combined_overlay_image || claim.boxed_overlay_image,
                },
                {
                  id: 'gradcam',
                  label: 'Grad-CAM Heatmap',
                  desc: 'Thermal Attention Map',
                  img: claim.gradcam_overlay_image,
                },
                {
                  id: 'boxes',
                  label: 'Graphic / Schematic',
                  desc: '2D Damage Blueprint',
                  img: claim.boxed_overlay_image,
                },
                {
                  id: 'original',
                  label: 'Original Car Photo',
                  desc: 'Real Vehicle Evidence',
                  img: claim.original_image,
                },
              ].map((item) => {
                const isSelected = activeVisualTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => setActiveVisualTab(item.id as any)}
                    className={`group flex flex-col items-center p-1.5 rounded-lg border transition text-left relative overflow-hidden ${
                      isSelected
                        ? 'bg-slate-800 border-cyan-400 ring-1 ring-cyan-400 shadow-md'
                        : 'bg-slate-950/70 border-slate-800 hover:border-slate-700 hover:bg-slate-800/50'
                    }`}
                  >
                    <div className="w-full h-14 bg-slate-950 rounded flex items-center justify-center overflow-hidden mb-1 relative">
                      {item.img ? (
                        <img
                          src={item.img}
                          alt={item.label}
                          className="w-full h-full object-cover group-hover:scale-105 transition duration-200"
                        />
                      ) : (
                        <span className="text-[10px] text-slate-500">N/A</span>
                      )}
                      {isSelected && (
                        <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-cyan-400 animate-pulse"></span>
                      )}
                    </div>
                    <span
                      className={`text-[11px] font-bold truncate w-full text-center ${
                        isSelected ? 'text-cyan-300' : 'text-slate-300'
                      }`}
                    >
                      {item.label}
                    </span>
                    <span className="text-[9px] text-slate-400 truncate w-full text-center">
                      {item.desc}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Explainability Legend */}
            <div className="bg-slate-900/60 p-3 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-400">
              <div className="flex items-center gap-3">
                <span className="font-semibold text-slate-300">Grad-CAM Attribution:</span>
                <span className="flex items-center gap-1">
                  <span className="w-3 h-3 rounded bg-red-600 inline-block"></span> High Attention (Deformation)
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-3 h-3 rounded bg-amber-500 inline-block"></span> Moderate Stress
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-3 h-3 rounded bg-blue-600 inline-block"></span> Background / Undamaged
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-500">ConvNet Target: Layer 4 Activations</span>
            </div>
          </div>

          {/* Detections List */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4">
            <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-2.5 flex items-center gap-1.5">
              <Wrench className="w-3.5 h-3.5 text-cyan-400" />
              Localized Parts & Damage Detections ({claim.detections.length})
            </h4>
            <div className="space-y-2">
              {claim.detections.map((det, i) => (
                <div
                  key={i}
                  className="bg-slate-900/80 rounded-lg p-2.5 border border-slate-800/80 flex items-center justify-between text-xs"
                >
                  <div className="flex items-center gap-2.5">
                    <span className="w-2 h-2 rounded-full bg-cyan-400"></span>
                    <div>
                      <strong className="text-white text-sm">{det.part}</strong>
                      <p className="text-slate-400 text-xs">{det.damage_type}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                        det.severity === 'severe'
                          ? 'bg-rose-950 text-rose-400 border border-rose-800'
                          : det.severity === 'moderate'
                          ? 'bg-amber-950 text-amber-400 border border-amber-800'
                          : 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                      }`}
                    >
                      {det.severity}
                    </span>
                    <span className="font-mono text-slate-400 text-xs">
                      {Math.round(det.confidence * 100)}% Match
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right Column: Fraud Screening & Cost Breakdown & Human Decision (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          {/* A. Fraud Screening & SHAP Card */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 shadow-sm">
            <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-rose-400" />
                <h3 className="font-semibold text-white text-sm">Fraud Risk Screening (XGBoost)</h3>
              </div>
              <span
                className={`text-xs px-2.5 py-0.5 rounded-full font-bold uppercase ${
                  claim.risk_tier === 'HIGH'
                    ? 'bg-rose-950 text-rose-400 border border-rose-800 animate-pulse'
                    : claim.risk_tier === 'MEDIUM'
                    ? 'bg-amber-950 text-amber-400 border border-amber-800'
                    : 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                }`}
              >
                {claim.risk_tier} RISK ({claim.fraud_score_percent}%)
              </span>
            </div>

            {/* Risk Gauge Bar */}
            <div className="space-y-1.5 mb-3">
              <div className="flex justify-between text-xs">
                <span className="text-slate-400">Calculated Fraud Probability</span>
                <span className="font-mono font-bold text-white">{claim.fraud_score_percent}%</span>
              </div>
              <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${
                    claim.fraud_score_percent >= 60
                      ? 'bg-rose-500'
                      : claim.fraud_score_percent >= 30
                      ? 'bg-amber-500'
                      : 'bg-emerald-500'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(5, claim.fraud_score_percent))}%` }}
                ></div>
              </div>
            </div>

            {/* Red Flags Triggered */}
            {claim.red_flags && claim.red_flags.length > 0 && (
              <div className="bg-rose-950/40 border border-rose-800/60 rounded-lg p-2.5 mb-3 space-y-1">
                <div className="flex items-center gap-1.5 text-rose-400 font-bold text-xs">
                  <AlertOctagon className="w-3.5 h-3.5" />
                  <span>Deterministic Anomalies Triggered:</span>
                </div>
                <ul className="text-xs text-rose-200/90 list-disc list-inside space-y-0.5">
                  {claim.red_flags.map((flag, idx) => (
                    <li key={idx}>{flag}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* SHAP Feature Explanations */}
            <div className="space-y-2">
              <h5 className="text-[11px] font-bold uppercase tracking-wider text-slate-400 flex items-center justify-between">
                <span>SHAP Feature Attributions</span>
                <span className="text-slate-500 font-normal">TreeSHAP Values</span>
              </h5>
              <div className="space-y-1.5">
                {claim.shap_explanation?.top_factors?.slice(0, 4).map((factor, idx) => (
                  <div key={idx} className="bg-slate-900/60 p-2 rounded border border-slate-800/60 text-xs">
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-medium text-slate-200">{factor.feature_name}</span>
                      <span
                        className={`font-mono font-semibold ${
                          factor.impact === 'increase_risk' ? 'text-rose-400' : 'text-emerald-400'
                        }`}
                      >
                        {factor.shap_value > 0 ? `+${factor.shap_value.toFixed(3)}` : factor.shap_value.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 leading-tight">{factor.reason}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* B. Repair Cost & Overrides Card */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 shadow-sm space-y-3">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800">
              <div className="flex items-center gap-2">
                <DollarSign className="w-4 h-4 text-emerald-400" />
                <h3 className="font-semibold text-white text-sm">Itemized Repair Estimate</h3>
              </div>
              <div className="text-right">
                <span className="font-mono text-base font-extrabold text-emerald-400">
                  ${(claim.adjusted_repair_cost || claim.estimated_repair_cost).toLocaleString(undefined, {
                    minimumFractionDigits: 2,
                    maximumFractionDigits: 2,
                  })}
                </span>
                {claim.adjusted_repair_cost && (
                  <span className="text-[10px] text-amber-400 block font-medium">Adjuster Override</span>
                )}
              </div>
            </div>

            {/* Cost Breakdown Summary Chips */}
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
                <span className="text-slate-400 block">Parts Total:</span>
                <span className="font-mono font-semibold text-white">
                  ${claim.cost_breakdown?.cost_summary?.parts_total?.toFixed(2) || '0.00'}
                </span>
              </div>
              <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
                <span className="text-slate-400 block">Labor Total:</span>
                <span className="font-mono font-semibold text-white">
                  ${claim.cost_breakdown?.cost_summary?.total_labor_cost?.toFixed(2) || '0.00'}
                </span>
              </div>
              <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
                <span className="text-slate-400 block">Paint & Materials:</span>
                <span className="font-mono font-semibold text-white">
                  ${claim.cost_breakdown?.cost_summary?.paint_materials?.toFixed(2) || '0.00'}
                </span>
              </div>
              <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
                <span className="text-slate-400 block">ADAS Calibration:</span>
                <span className="font-mono font-semibold text-white">
                  ${claim.cost_breakdown?.cost_summary?.adas_calibration_fee?.toFixed(2) || '0.00'}
                </span>
              </div>
            </div>

            {/* Line Items Table */}
            <div className="max-h-40 overflow-y-auto space-y-1.5 pr-1">
              {claim.cost_breakdown?.line_items?.map((item, idx) => (
                <div
                  key={idx}
                  className="bg-slate-900/40 p-2 rounded border border-slate-800/60 flex items-center justify-between text-xs"
                >
                  <div>
                    <span className="font-medium text-slate-200">{item.part_name}</span>
                    <span className="text-slate-500 text-[10px] block">
                      {item.action} • {item.body_labor_hours + item.paint_labor_hours} hrs
                    </span>
                  </div>
                  <span className="font-mono font-semibold text-slate-300">${item.line_total.toFixed(2)}</span>
                </div>
              ))}
            </div>

            {/* Override input trigger */}
            <div className="pt-2 border-t border-slate-800/60 flex items-center justify-between">
              <span className="text-xs text-slate-400">Adjust Payout Total:</span>
              <div className="flex items-center gap-1.5">
                <span className="text-xs text-slate-400">$</span>
                <input
                  type="number"
                  value={overrideCost}
                  onChange={(e) => setOverrideCost(e.target.value)}
                  className="w-24 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs font-mono text-white text-right focus:border-cyan-500 focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* C. Human-in-the-Loop Decision Actions */}
          <div className="bg-slate-950 rounded-xl border border-slate-800 p-4 shadow-sm space-y-3">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
              <FileCheck2 className="w-3.5 h-3.5 text-cyan-400" />
              Adjuster Decision & Override
            </h4>

            {/* Notes field */}
            <div>
              <label className="text-xs text-slate-400 block mb-1">
                Mandatory Decision Rationale & Compliance Notes:
              </label>
              <textarea
                rows={2}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Enter justification (e.g. 'Damage consistent with police report, labor adjusted for repairable bumper...')"
                className="w-full bg-slate-900 border border-slate-800 rounded-lg p-2.5 text-xs text-slate-200 placeholder-slate-500 focus:border-cyan-500 focus:outline-none transition"
              />
            </div>

            {/* Action Buttons */}
            <div className="grid grid-cols-2 gap-2">
              <button
                disabled={isSubmittingDecision}
                onClick={() => handleDecisionSubmit('APPROVE')}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold shadow-lg shadow-emerald-700/20 transition disabled:opacity-50"
              >
                <CheckCircle className="w-3.5 h-3.5" />
                <span>Approve Claim</span>
              </button>

              <button
                disabled={isSubmittingDecision}
                onClick={() => handleDecisionSubmit('FLAG_SIU')}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-rose-700 hover:bg-rose-600 text-white text-xs font-bold shadow-lg shadow-rose-900/30 transition disabled:opacity-50"
              >
                <ShieldAlert className="w-3.5 h-3.5" />
                <span>Flag for SIU</span>
              </button>

              <button
                disabled={isSubmittingDecision}
                onClick={() => handleDecisionSubmit('REQUEST_INFO')}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-sky-700 hover:bg-sky-600 text-white text-xs font-medium transition disabled:opacity-50"
              >
                <HelpCircle className="w-3.5 h-3.5" />
                <span>Re-inspect / Photos</span>
              </button>

              <button
                disabled={isSubmittingDecision}
                onClick={() => handleDecisionSubmit('REJECT')}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium border border-slate-700 transition disabled:opacity-50"
              >
                <XCircle className="w-3.5 h-3.5 text-rose-400" />
                <span>Reject Claim</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
