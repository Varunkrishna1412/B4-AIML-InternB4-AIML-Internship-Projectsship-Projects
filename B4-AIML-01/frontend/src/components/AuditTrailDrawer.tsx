import React, { useEffect, useState } from 'react';
import { AuditLogItem } from '../types';
import { api } from '../services/api';
import { X, History, CheckCircle, ShieldAlert, Wrench, Clock, FileText } from 'lucide-react';

interface AuditTrailDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  claimId: string;
  claimNumber: string;
}

export const AuditTrailDrawer: React.FC<AuditTrailDrawerProps> = ({
  isOpen,
  onClose,
  claimId,
  claimNumber,
}) => {
  const [logs, setLogs] = useState<AuditLogItem[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (isOpen) {
      setLoading(true);
      api.getAuditLogs(claimId)
        .then(setLogs)
        .catch(console.error)
        .finally(() => setLoading(false));
    }
  }, [isOpen, claimId]);

  if (!isOpen) return null;

  const getActionIcon = (action: string) => {
    switch (action.toUpperCase()) {
      case 'APPROVE':
      case 'APPROVED':
        return <CheckCircle className="w-4 h-4 text-emerald-400" />;
      case 'FLAG_SIU':
      case 'SIU_FLAGGED':
        return <ShieldAlert className="w-4 h-4 text-rose-400" />;
      case 'INGEST_AND_SCORE':
        return <Wrench className="w-4 h-4 text-cyan-400" />;
      default:
        return <Clock className="w-4 h-4 text-amber-400" />;
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs animate-in fade-in duration-150">
      <div className="bg-slate-900 border-l border-slate-800 w-full max-w-md h-full flex flex-col shadow-2xl animate-in slide-in-from-right duration-200">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-slate-800 bg-slate-950/50">
          <div className="flex items-center gap-2">
            <History className="w-5 h-5 text-cyan-400" />
            <div>
              <h3 className="font-bold text-sm text-white">Decision Audit Trail</h3>
              <p className="text-xs text-slate-400 font-mono">{claimNumber}</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Audit Log Timeline */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {loading ? (
            <div className="text-center py-12 text-slate-500 text-xs">
              <div className="w-6 h-6 border-2 border-cyan-500 border-t-transparent rounded-full animate-spin mx-auto mb-2"></div>
              Loading regulatory audit trail...
            </div>
          ) : logs.length === 0 ? (
            <div className="text-center py-12 text-slate-500 text-xs">
              No audit logs recorded for this claim.
            </div>
          ) : (
            <div className="relative border-l border-slate-800 ml-3 space-y-6">
              {logs.map((log) => (
                <div key={log.id} className="relative pl-6">
                  {/* Timeline icon */}
                  <div className="absolute -left-2.5 top-0.5 bg-slate-900 border border-slate-700 rounded-full p-1 shadow">
                    {getActionIcon(log.action)}
                  </div>

                  <div className="bg-slate-950 p-3 rounded-lg border border-slate-800/80 space-y-1.5 shadow-sm">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-xs text-white uppercase tracking-wider">
                        {log.action.replace('_', ' ')}
                      </span>
                      <span className="text-[10px] text-slate-500 font-mono">
                        {new Date(log.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </div>

                    <div className="text-xs text-slate-300">
                      Actor: <strong className="text-cyan-400">{log.actor_name}</strong>{' '}
                      <span className="text-slate-500">({log.actor_role})</span>
                    </div>

                    {log.rationale && (
                      <p className="text-xs text-slate-400 italic bg-slate-900/60 p-2 rounded border border-slate-800/40">
                        "{log.rationale}"
                      </p>
                    )}

                    <div className="text-[10px] text-slate-500 font-mono">
                      {new Date(log.timestamp).toLocaleDateString()}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
