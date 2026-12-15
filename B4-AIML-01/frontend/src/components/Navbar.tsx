import React from 'react';
import { ShieldAlert, BarChart3, RotateCcw, Plus, Activity, Car } from 'lucide-react';

interface NavbarProps {
  onOpenAnalytics: () => void;
  onOpenNewClaim: () => void;
  onResetData: () => void;
  isResetting: boolean;
  totalClaimsCount: number;
}

export const Navbar: React.FC<NavbarProps> = ({
  onOpenAnalytics,
  onOpenNewClaim,
  onResetData,
  isResetting,
  totalClaimsCount,
}) => {
  return (
    <header className="bg-slate-900/90 backdrop-blur border-b border-slate-800 sticky top-0 z-30 px-6 py-3.5">
      <div className="max-w-7xl mx-auto flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-600 to-blue-500 flex items-center justify-center shadow-lg shadow-cyan-500/20 text-white">
            <ShieldAlert className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="font-bold text-lg text-white tracking-tight">InsureClaim Vision</h1>
              <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800/60 uppercase tracking-wider">
                AI Adjuster Platform
              </span>
            </div>
            <p className="text-xs text-slate-400 flex items-center gap-2">
              <span>Computer Vision • Grad-CAM • XGBoost & SHAP Fraud Screening</span>
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
              <span className="text-emerald-400 font-medium">Models Live</span>
            </p>
          </div>
        </div>

        {/* Right actions */}
        <div className="flex items-center gap-3">
          <button
            onClick={onOpenAnalytics}
            className="flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-sm font-medium transition border border-slate-700/60"
            title="View Operations & Fraud Savings Analytics"
          >
            <BarChart3 className="w-4 h-4 text-cyan-400" />
            <span>Analytics</span>
          </button>

          <button
            onClick={onResetData}
            disabled={isResetting}
            className="flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-800/60 hover:bg-slate-800 text-slate-300 text-sm font-medium transition border border-slate-700/40 disabled:opacity-50"
            title="Reset and reload default test claims"
          >
            <RotateCcw className={`w-3.5 h-3.5 text-amber-400 ${isResetting ? 'animate-spin' : ''}`} />
            <span>Reset Demo</span>
          </button>

          <button
            onClick={onOpenNewClaim}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white text-sm font-semibold shadow-lg shadow-cyan-600/25 transition active:scale-95"
          >
            <Plus className="w-4 h-4" />
            <span>New Claim Ingest</span>
          </button>
        </div>
      </div>
    </header>
  );
};
