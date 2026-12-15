import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { ClaimsQueue } from './components/ClaimsQueue';
import { ClaimDetailView } from './components/ClaimDetailView';
import { AnalyticsModal } from './components/AnalyticsModal';
import { NewClaimModal } from './components/NewClaimModal';
import { AuditTrailDrawer } from './components/AuditTrailDrawer';
import { ClaimSummary, ClaimDetail } from './types';
import { api } from './services/api';
import { AlertCircle } from 'lucide-react';

export const App: React.FC = () => {
  const [claims, setClaims] = useState<ClaimSummary[]>([]);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [selectedClaimDetail, setSelectedClaimDetail] = useState<ClaimDetail | null>(null);
  
  const [isLoadingQueue, setIsLoadingQueue] = useState<boolean>(true);
  const [isLoadingDetail, setIsLoadingDetail] = useState<boolean>(false);
  const [isSubmittingDecision, setIsSubmittingDecision] = useState<boolean>(false);
  const [isResetting, setIsResetting] = useState<boolean>(false);

  // Modals
  const [isAnalyticsOpen, setIsAnalyticsOpen] = useState<boolean>(false);
  const [isNewClaimOpen, setIsNewClaimOpen] = useState<boolean>(false);
  const [isAuditOpen, setIsAuditOpen] = useState<boolean>(false);

  // Load claims queue
  const loadClaims = async (preferredId?: string) => {
    setIsLoadingQueue(true);
    try {
      const data = await api.getClaims();
      setClaims(data);
      if (data.length > 0) {
        const idToSelect = preferredId || (selectedClaimId ? selectedClaimId : data[0].id);
        const exists = data.some((c) => c.id === idToSelect);
        const targetId = exists ? idToSelect : data[0].id;
        setSelectedClaimId(targetId);
        await loadClaimDetail(targetId);
      } else {
        setSelectedClaimId(null);
        setSelectedClaimDetail(null);
      }
    } catch (err) {
      console.error('Failed to load claims', err);
    } finally {
      setIsLoadingQueue(false);
    }
  };

  // Load single claim detail
  const loadClaimDetail = async (id: string) => {
    setIsLoadingDetail(true);
    try {
      const detail = await api.getClaimDetail(id);
      setSelectedClaimDetail(detail);
    } catch (err) {
      console.error('Failed to load claim detail', err);
    } finally {
      setIsLoadingDetail(false);
    }
  };

  useEffect(() => {
    loadClaims();
  }, []);

  const handleSelectClaim = (id: string) => {
    setSelectedClaimId(id);
    loadClaimDetail(id);
  };

  const handleAdjusterDecision = async (decision: {
    action: string;
    adjuster_notes: string;
    adjusted_cost?: number;
    adjusted_severity?: string;
  }) => {
    if (!selectedClaimId) return;
    setIsSubmittingDecision(true);
    try {
      const updated = await api.submitAdjusterDecision(selectedClaimId, decision);
      setSelectedClaimDetail(updated);
      // Refresh summary in queue
      await loadClaims(selectedClaimId);
    } catch (err) {
      console.error('Failed to record adjuster decision', err);
      alert('Failed to submit decision.');
    } finally {
      setIsSubmittingDecision(false);
    }
  };

  const handleResetData = async () => {
    if (confirm('Reset and re-seed all test claims with simulated damage images and fraud factors?')) {
      setIsResetting(true);
      try {
        await api.resetSeedData();
        await loadClaims();
      } catch (err) {
        console.error('Failed to reset data', err);
      } finally {
        setIsResetting(false);
      }
    }
  };

  const handleClaimCreated = async (newId: string) => {
    await loadClaims(newId);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Header */}
      <Navbar
        onOpenAnalytics={() => setIsAnalyticsOpen(true)}
        onOpenNewClaim={() => setIsNewClaimOpen(true)}
        onResetData={handleResetData}
        isResetting={isResetting}
        totalClaimsCount={claims.length}
      />

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Left Side: Claims Queue (4 cols) */}
        <div className="xl:col-span-4 h-[calc(100vh-120px)] sticky top-20">
          <ClaimsQueue
            claims={claims}
            selectedClaimId={selectedClaimId}
            onSelectClaim={handleSelectClaim}
            isLoading={isLoadingQueue}
          />
        </div>

        {/* Right Side: Detailed Inspection Workspace (8 cols) */}
        <div className="xl:col-span-8 min-h-[calc(100vh-120px)]">
          {isLoadingDetail ? (
            <div className="bg-slate-900 rounded-xl border border-slate-800 p-12 flex flex-col items-center justify-center h-full text-slate-400">
              <div className="w-8 h-8 border-2 border-cyan-500 border-t-transparent rounded-full animate-spin mb-3"></div>
              Loading Computer Vision & Fraud attributions...
            </div>
          ) : selectedClaimDetail ? (
            <ClaimDetailView
              claim={selectedClaimDetail}
              onDecision={handleAdjusterDecision}
              onOpenAudit={() => setIsAuditOpen(true)}
              isSubmittingDecision={isSubmittingDecision}
            />
          ) : (
            <div className="bg-slate-900 rounded-xl border border-slate-800 p-12 flex flex-col items-center justify-center h-full text-slate-500">
              <AlertCircle className="w-8 h-8 mb-2" />
              Select a claim from the queue to inspect damage and review fraud indicators.
            </div>
          )}
        </div>
      </main>

      {/* Modals & Drawers */}
      <AnalyticsModal
        isOpen={isAnalyticsOpen}
        onClose={() => setIsAnalyticsOpen(false)}
      />

      <NewClaimModal
        isOpen={isNewClaimOpen}
        onClose={() => setIsNewClaimOpen(false)}
        onClaimCreated={handleClaimCreated}
      />

      {selectedClaimDetail && (
        <AuditTrailDrawer
          isOpen={isAuditOpen}
          onClose={() => setIsAuditOpen(false)}
          claimId={selectedClaimDetail.id}
          claimNumber={selectedClaimDetail.claim_number}
        />
      )}
    </div>
  );
};
