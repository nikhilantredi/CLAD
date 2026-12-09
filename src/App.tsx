import { useCallback, useEffect, useState } from 'react';
import { PaymentCheckView } from './components/PaymentCheckView';
import { MonitorView } from './components/MonitorView';
import { IdentityGraphView } from './components/IdentityGraphView';
import { EvaluationAuditView } from './components/EvaluationAuditView';
import type { AuditRecord, DashboardPayload, ScenarioPreset } from './types/clad';

type TabId = 'check' | 'monitor' | 'graph' | 'evaluation';

const NAV_TABS: Array<{ id: TabId; label: string }> = [
  { id: 'check', label: 'Payment Check' },
  { id: 'monitor', label: 'Operations Monitor' },
  { id: 'graph', label: 'Identity Graph' },
  { id: 'evaluation', label: 'Evaluation & Audit' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('check');
  const [dashboard, setDashboard] = useState<DashboardPayload | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioPreset[]>([]);
  const [auditEvents, setAuditEvents] = useState<AuditRecord[]>([]);

  const refreshData = useCallback(async () => {
    try {
      const [dashRes, audRes] = await Promise.all([
        fetch('/api/dashboard'),
        fetch('/api/audit?limit=100'),
      ]);
      if (dashRes.ok) {
        setDashboard(await dashRes.json());
      }
      if (audRes.ok) {
        const audJson = await audRes.json();
        setAuditEvents(audJson.events || []);
      }
    } catch {
      // handled gracefully by child views
    }
  }, []);

  useEffect(() => {
    fetch('/api/scenarios')
      .then((r) => r.json())
      .then((d) => setScenarios(d.scenarios || []))
      .catch(() => {});
    refreshData();
  }, [refreshData]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('check');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            CLAD
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            {NAV_TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`py-5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-slate-900 text-slate-900'
                      : 'border-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => setActiveTab('check')}
              className="px-4 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Simulate Payment
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1360px] mx-auto px-6 py-8">
        {activeTab === 'check' && (
          <PaymentCheckView scenarios={scenarios} onAuditUpdated={refreshData} />
        )}
        {activeTab === 'monitor' && (
          <MonitorView dashboard={dashboard} auditEvents={auditEvents} />
        )}
        {activeTab === 'graph' && (
          <IdentityGraphView clusters={dashboard?.graph_clusters || []} />
        )}
        {activeTab === 'evaluation' && (
          <EvaluationAuditView dashboard={dashboard} auditEvents={auditEvents} />
        )}
      </main>
    </div>
  );
}
