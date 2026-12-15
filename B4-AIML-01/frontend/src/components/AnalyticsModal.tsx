import React, { useEffect, useState } from 'react';
import { AnalyticsDashboard } from '../types';
import { api } from '../services/api';
import { X, TrendingUp, ShieldCheck, ShieldAlert, DollarSign, Clock, Users } from 'lucide-react';

interface AnalyticsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const AnalyticsModal: React.FC<AnalyticsModalProps> = ({ isOpen, onClose }) => {
  const [data, setData] = useState<AnalyticsDashboard | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (isOpen) {
      setLoading(true);
      api.getAnalytics()
        .then(setData)
        .catch(console.error)
        .finally(() => setLoading(false));
    }
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-3xl overflow-hidden shadow-2xl animate-in fade-in zoom-in-95 duration-200">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-slate-950/50">
          <div className="flex items-center gap-2.5">
            <TrendingUp className="w-5 h-5 text-cyan-400" />
            <h3 className="font-bold text-lg text-white">Claims Operations & Fraud Analytics</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 space-y-6 max-h-[80vh] overflow-y-auto">
          {loading || !data ? (
            <div className="py-16 text-center text-slate-400 text-sm">
              <div className="w-8 h-8 border-2 border-cyan-500 border-t-transparent rounded-full animate-spin mx-auto mb-3"></div>
              Computing live actuarial & computer vision metrics...
            </div>
          ) : (
            <>
              {/* Financial KPIs */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-slate-950 p-4 rounded-xl border border-slate-800/80">
                  <div className="flex items-center justify-between text-slate-400 text-xs mb-1">
                    <span>Total Estimated Payout</span>
                    <DollarSign className="w-4 h-4 text-cyan-400" />
                  </div>
                  <div className="text-xl font-bold font-mono text-white">
                    ${data.financials.total_estimated_payout.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                  </div>
                  <span className="text-[11px] text-slate-500">Across {data.summary.total_claims} motor claims</span>
                </div>

                <div className="bg-slate-950 p-4 rounded-xl border border-emerald-900/40 bg-emerald-950/10">
                  <div className="flex items-center justify-between text-emerald-400 text-xs mb-1">
                    <span>Fraud Losses Mitigated</span>
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                  </div>
                  <div className="text-xl font-bold font-mono text-emerald-400">
                    ${data.financials.fraud_losses_mitigated.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                  </div>
                  <span className="text-[11px] text-emerald-600">Saved by SIU fraud screening</span>
                </div>

                <div className="bg-slate-950 p-4 rounded-xl border border-slate-800/80">
                  <div className="flex items-center justify-between text-slate-400 text-xs mb-1">
                    <span>Average Payout / Claim</span>
                    <Clock className="w-4 h-4 text-cyan-400" />
                  </div>
                  <div className="text-xl font-bold font-mono text-white">
                    ${data.financials.avg_claim_cost.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                  </div>
                  <span className="text-[11px] text-slate-500">Avg. turnaround 1.4 hrs</span>
                </div>
              </div>

              {/* Status & Efficiency Breakdown */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                  <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-3">
                    Claims Status Distribution
                  </h4>
                  <div className="space-y-2 text-xs">
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Approved</span>
                      <span className="font-mono font-bold text-emerald-400">{data.summary.approved}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">SIU Flagged (High Fraud)</span>
                      <span className="font-mono font-bold text-rose-400">{data.summary.siu_flagged}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Under Review</span>
                      <span className="font-mono font-bold text-amber-400">{data.summary.under_review}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Pending Review</span>
                      <span className="font-mono font-bold text-blue-400">{data.summary.pending_review}</span>
                    </div>
                  </div>
                </div>

                <div className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                  <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-3">
                    Human-in-the-Loop Efficiency
                  </h4>
                  <div className="space-y-2 text-xs">
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Straight-Through Processing (STP)</span>
                      <span className="font-mono font-bold text-cyan-400">
                        {data.operational_efficiency.straight_through_processing_rate}%
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Human Override Rate</span>
                      <span className="font-mono font-bold text-purple-400">
                        {data.operational_efficiency.human_override_rate_percent}%
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-slate-400">Audited Compliance Actions</span>
                      <span className="font-mono font-bold text-white">
                        {data.operational_efficiency.total_audited_actions}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
