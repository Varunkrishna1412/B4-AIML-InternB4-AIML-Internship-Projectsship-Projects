import {
  ClaimSummary,
  ClaimDetail,
  AuditLogItem,
  AnalyticsDashboard
} from '../types';

const API_BASE = '/api';

export const api = {
  // Claims
  async getClaims(status?: string, riskTier?: string, search?: string): Promise<ClaimSummary[]> {
    const params = new URLSearchParams();
    if (status && status !== 'ALL') params.append('status', status);
    if (riskTier && riskTier !== 'ALL') params.append('risk_tier', riskTier);
    if (search) params.append('search', search);

    const res = await fetch(`${API_BASE}/claims?${params.toString()}`);
    if (!res.ok) throw new Error('Failed to fetch claims');
    return res.json();
  },

  async getClaimDetail(id: string): Promise<ClaimDetail> {
    const res = await fetch(`${API_BASE}/claims/${id}`);
    if (!res.ok) throw new Error('Failed to fetch claim detail');
    return res.json();
  },

  async submitAdjusterDecision(
    id: string,
    decision: {
      action: string;
      adjuster_notes: string;
      actor_id?: string;
      actor_name?: string;
      adjusted_cost?: number;
      adjusted_severity?: string;
    }
  ): Promise<ClaimDetail> {
    const res = await fetch(`${API_BASE}/claims/${id}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(decision),
    });
    if (!res.ok) throw new Error('Failed to record adjuster decision');
    return res.json();
  },

  async createClaim(data: any): Promise<ClaimDetail> {
    const res = await fetch(`${API_BASE}/claims`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) throw new Error('Failed to create claim');
    return res.json();
  },

  async resetSeedData(): Promise<void> {
    const res = await fetch(`${API_BASE}/claims/seed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    });
    if (!res.ok) throw new Error('Failed to reset sample data');
  },

  // Audit Logs
  async getAuditLogs(claimId?: string): Promise<AuditLogItem[]> {
    const params = new URLSearchParams();
    if (claimId) params.append('claim_id', claimId);
    const res = await fetch(`${API_BASE}/audit?${params.toString()}`);
    if (!res.ok) throw new Error('Failed to fetch audit trail');
    return res.json();
  },

  // Analytics
  async getAnalytics(): Promise<AnalyticsDashboard> {
    const res = await fetch(`${API_BASE}/analytics/dashboard`);
    if (!res.ok) throw new Error('Failed to fetch analytics metrics');
    return res.json();
  },

  // Scenarios
  async getSampleScenarios(): Promise<Array<{ id: string; name: string; description: string; default_severity: string }>> {
    const res = await fetch(`${API_BASE}/vision/sample-scenarios`);
    if (!res.ok) throw new Error('Failed to fetch sample scenarios');
    return res.json();
  }
};
