import React, { useState } from 'react';
import { ClaimSummary } from '../types';
import { Search, Filter, AlertTriangle, ShieldCheck, ShieldAlert, ArrowRight, Clock, AlertCircle } from 'lucide-react';

interface ClaimsQueueProps {
  claims: ClaimSummary[];
  selectedClaimId: string | null;
  onSelectClaim: (id: string) => void;
  isLoading: boolean;
}

export const ClaimsQueue: React.FC<ClaimsQueueProps> = ({
  claims,
  selectedClaimId,
  onSelectClaim,
  isLoading,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [riskFilter, setRiskFilter] = useState('ALL');

  const filteredClaims = claims.filter((c) => {
    const matchesSearch =
      c.claim_number.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.policyholder_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.vehicle_model.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.vehicle_make.toLowerCase().includes(searchTerm.toLowerCase());

    const matchesStatus = statusFilter === 'ALL' || c.status === statusFilter;
    const matchesRisk = riskFilter === 'ALL' || c.risk_tier === riskFilter;

    return matchesSearch && matchesStatus && matchesRisk;
  });

  const getStatusBadge = (status: string) => {
    switch (status) {
      case 'APPROVED':
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-800/60">
            <ShieldCheck className="w-3.5 h-3.5" /> Approved
          </span>
        );
      case 'SIU_FLAGGED':
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-rose-950/80 text-rose-400 border border-rose-800/60 animate-pulse">
            <ShieldAlert className="w-3.5 h-3.5" /> SIU Flagged
          </span>
        );
      case 'UNDER_REVIEW':
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-950/80 text-amber-400 border border-amber-800/60">
            <Clock className="w-3.5 h-3.5" /> Under Review
          </span>
        );
      case 'REJECTED':
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-400 border border-slate-700">
            <AlertCircle className="w-3.5 h-3.5" /> Rejected
          </span>
        );
      case 'INFO_REQUESTED':
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-sky-950/80 text-sky-400 border border-sky-800/60">
            <AlertCircle className="w-3.5 h-3.5" /> Re-inspect
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-blue-950/80 text-blue-400 border border-blue-800/60">
            <Clock className="w-3.5 h-3.5" /> Pending Review
          </span>
        );
    }
  };

  const getSeverityBadge = (severity: string) => {
    switch (severity?.toLowerCase()) {
      case 'minor':
        return <span className="text-xs px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800/40 font-medium">Minor</span>;
      case 'moderate':
        return <span className="text-xs px-2 py-0.5 rounded bg-amber-950 text-amber-400 border border-amber-800/40 font-medium">Moderate</span>;
      case 'severe':
        return <span className="text-xs px-2 py-0.5 rounded bg-red-950 text-red-400 border border-red-800/40 font-medium">Severe</span>;
      default:
        return null;
    }
  };

  const getRiskPill = (tier: string, score: number) => {
    if (tier === 'HIGH' || score >= 60) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-bold bg-rose-500/20 text-rose-400 border border-rose-500/30">
          <AlertTriangle className="w-3 h-3" /> {score}% High Risk
        </span>
      );
    } else if (tier === 'MEDIUM' || score >= 30) {
      return (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-amber-500/20 text-amber-400 border border-amber-500/30">
          {score}% Med Risk
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
        {score}% Low Risk
      </span>
    );
  };

  return (
    <div className="bg-slate-900 rounded-xl border border-slate-800 p-4 shadow-xl flex flex-col h-full">
      {/* Header & Search */}
      <div className="space-y-3 mb-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h2 className="font-semibold text-white text-base">Adjuster Claims Queue</h2>
            <span className="px-2 py-0.5 rounded-full text-xs bg-slate-800 text-slate-400 border border-slate-700">
              {filteredClaims.length} active
            </span>
          </div>
        </div>

        {/* Search input */}
        <div className="relative">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search claim #, driver, or vehicle..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-9 pr-3 py-2 text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500 transition"
          />
        </div>

        {/* Filter chips */}
        <div className="flex flex-wrap gap-1.5 pt-1">
          {['ALL', 'PENDING_REVIEW', 'SIU_FLAGGED', 'UNDER_REVIEW', 'APPROVED'].map((st) => (
            <button
              key={st}
              onClick={() => setStatusFilter(st)}
              className={`text-xs px-2.5 py-1 rounded-md font-medium transition ${
                statusFilter === st
                  ? 'bg-cyan-600 text-white'
                  : 'bg-slate-800/80 text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              {st === 'ALL' ? 'All Claims' : st.replace('_', ' ')}
            </button>
          ))}
        </div>
      </div>

      {/* Claims List */}
      <div className="flex-1 overflow-y-auto space-y-2.5 pr-1">
        {isLoading ? (
          <div className="flex flex-col items-center justify-center py-12 text-slate-500 text-sm">
            <div className="w-6 h-6 border-2 border-cyan-500 border-t-transparent rounded-full animate-spin mb-2"></div>
            Loading claims queue...
          </div>
        ) : filteredClaims.length === 0 ? (
          <div className="text-center py-12 text-slate-500 text-sm bg-slate-950/40 rounded-lg border border-slate-800/60 p-6">
            No claims found matching current filters.
          </div>
        ) : (
          filteredClaims.map((c) => {
            const isSelected = selectedClaimId === c.id;
            return (
              <div
                key={c.id}
                onClick={() => onSelectClaim(c.id)}
                className={`p-3.5 rounded-lg border cursor-pointer transition relative group ${
                  isSelected
                    ? 'bg-slate-800/90 border-cyan-500/80 shadow-md shadow-cyan-950/40 ring-1 ring-cyan-500/40'
                    : 'bg-slate-950/60 hover:bg-slate-800/50 border-slate-800/80'
                }`}
              >
                {/* Top line: claim number & status */}
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-mono text-xs font-bold text-cyan-400">
                    {c.claim_number}
                  </span>
                  {getStatusBadge(c.status)}
                </div>

                {/* Policyholder & Vehicle */}
                <div className="mb-2">
                  <h4 className="text-sm font-semibold text-white group-hover:text-cyan-200 transition">
                    {c.policyholder_name}
                  </h4>
                  <p className="text-xs text-slate-400">
                    {c.vehicle_year} {c.vehicle_make} {c.vehicle_model} •{' '}
                    <span className="text-slate-500">{c.vehicle_type}</span>
                  </p>
                </div>

                {/* Badges line: Severity, Risk, Cost */}
                <div className="flex items-center justify-between pt-1 border-t border-slate-800/60 text-xs">
                  <div className="flex items-center gap-1.5">
                    {getSeverityBadge(c.overall_severity)}
                    {getRiskPill(c.risk_tier, c.fraud_score_percent)}
                  </div>
                  <div className="text-right">
                    <span className="text-slate-400 font-mono text-[11px] block">
                      {c.adjusted_repair_cost ? 'Adjusted Est.' : 'AI Est.'}
                    </span>
                    <span className="text-emerald-400 font-bold font-mono text-sm">
                      ${(c.adjusted_repair_cost || c.estimated_repair_cost).toLocaleString(undefined, {
                        minimumFractionDigits: 2,
                        maximumFractionDigits: 2,
                      })}
                    </span>
                  </div>
                </div>

                {/* Indicator icon */}
                <ArrowRight
                  className={`w-4 h-4 absolute right-2.5 top-1/2 -translate-y-1/2 text-cyan-400 opacity-0 group-hover:opacity-100 transition-all ${
                    isSelected ? 'opacity-100' : ''
                  }`}
                />
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
