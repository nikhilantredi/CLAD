import { useMemo, useState } from 'react';
import type { GraphClusterView } from '../types/clad';

interface Props {
  clusters: GraphClusterView[];
}

export function IdentityGraphView({ clusters }: Props) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);

  const cluster = clusters[selectedIdx] || null;

  const layout = useMemo(() => {
    if (!cluster) return { positions: new Map<string, { x: number; y: number }>() };
    const positions = new Map<string, { x: number; y: number }>();

    const infraNodes = cluster.nodes.filter((n) => n.kind === 'address' || n.kind === 'phone' || n.kind === 'device');
    const userNodes = cluster.nodes.filter((n) => n.kind === 'user');
    const payeeNodes = cluster.nodes.filter((n) => n.kind === 'payee');

    const placeColumn = (nodes: typeof cluster.nodes, x: number, height: number) => {
      const step = height / Math.max(1, nodes.length + 1);
      nodes.forEach((n, i) => {
        positions.set(n.id, { x, y: Math.round((i + 1) * step) });
      });
    };

    placeColumn(infraNodes, 160, 420);
    placeColumn(userNodes, 430, 420);
    placeColumn(payeeNodes, 700, 420);

    return { positions };
  }, [cluster]);

  if (!cluster) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
        No identity ring clusters loaded yet.
      </div>
    );
  }

  const activeNode = cluster.nodes.find((n) => n.id === selectedNodeId) || cluster.nodes[0];
  const connectedEdges = cluster.edges.filter(
    (e) => e.source === activeNode?.id || e.target === activeNode?.id,
  );

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Identity &amp; Payee Bipartite Ring Explorer
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Visualizes actual synthetic identity clusters from the generated dataset, showing shared phone/address/device links and bust-out transfers to mule payees.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
            {clusters.map((c, idx) => (
              <button
                key={c.cluster_id}
                type="button"
                onClick={() => {
                  setSelectedIdx(idx);
                  setSelectedNodeId(null);
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  idx === selectedIdx
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {c.ring_label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-8 border border-slate-200 rounded-lg bg-slate-50/50 p-3 overflow-x-auto">
            <svg viewBox="0 0 860 430" className="w-full h-auto min-w-[600px]">
              {/* Column headers */}
              <text x="160" y="24" textAnchor="middle" fontSize="11" fontWeight="600" fill="#475569">
                Shared Identity Attributes
              </text>
              <text x="430" y="24" textAnchor="middle" fontSize="11" fontWeight="600" fill="#475569">
                Ring Accounts
              </text>
              <text x="700" y="24" textAnchor="middle" fontSize="11" fontWeight="600" fill="#475569">
                Bust-Out Mule Payees
              </text>

              {/* Edges */}
              {cluster.edges.map((edge, idx) => {
                const p1 = layout.positions.get(edge.source);
                const p2 = layout.positions.get(edge.target);
                if (!p1 || !p2) return null;
                const isHighlighted =
                  edge.source === activeNode?.id || edge.target === activeNode?.id;
                const isBustout = edge.relation === 'bustout_transfer';
                return (
                  <line
                    key={idx}
                    x1={p1.x}
                    y1={p1.y}
                    x2={p2.x}
                    y2={p2.y}
                    stroke={isBustout ? '#dc2626' : isHighlighted ? '#0f172a' : '#cbd5e1'}
                    strokeWidth={isHighlighted ? 2.2 : 1.2}
                    strokeDasharray={isBustout ? '4 3' : undefined}
                  />
                );
              })}

              {/* Nodes */}
              {cluster.nodes.map((node) => {
                const pos = layout.positions.get(node.id);
                if (!pos) return null;
                const isSelected = activeNode?.id === node.id;
                const fill =
                  node.kind === 'payee'
                    ? '#dc2626'
                    : node.kind === 'user'
                    ? '#0f172a'
                    : '#d97706';

                return (
                  <g
                    key={node.id}
                    onClick={() => setSelectedNodeId(node.id)}
                    className="cursor-pointer"
                  >
                    <circle
                      cx={pos.x}
                      cy={pos.y}
                      r={isSelected ? 11 : 8}
                      fill={fill}
                      stroke={isSelected ? '#0f172a' : '#ffffff'}
                      strokeWidth={isSelected ? 3 : 2}
                    />
                    <text
                      x={pos.x + (node.kind === 'payee' ? 14 : node.kind === 'user' ? 0 : -14)}
                      y={node.kind === 'user' ? pos.y - 14 : pos.y + 4}
                      textAnchor={
                        node.kind === 'payee' ? 'start' : node.kind === 'user' ? 'middle' : 'end'
                      }
                      fontSize="11"
                      fontFamily="JetBrains Mono"
                      fill="#0f172a"
                    >
                      {node.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="lg:col-span-4 border border-slate-200 rounded-lg p-5 space-y-4">
            <div>
              <div className="text-xs text-slate-500">Selected Graph Node</div>
              <div className="text-lg font-mono font-semibold text-slate-900 mt-0.5">
                {activeNode?.label}
              </div>
              <div className="text-xs text-slate-600 mt-1">
                Entity type: <span className="font-medium text-slate-900">{activeNode?.kind}</span> ·{' '}
                {connectedEdges.length} graph links
              </div>
            </div>

            <div className="border-t border-slate-100 pt-3 space-y-2">
              <div className="text-xs font-semibold text-slate-700">Connected Edges</div>
              <ul className="space-y-1.5 text-xs font-mono text-slate-700">
                {connectedEdges.map((e, i) => (
                  <li key={i} className="flex items-center justify-between gap-2 py-1 border-b border-slate-50">
                    <span className="truncate">
                      {e.source === activeNode?.id ? e.target : e.source}
                    </span>
                    <span className="text-slate-500 shrink-0">{e.relation}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="border-t border-slate-100 pt-3 text-xs text-slate-600">
              In CLAD, raw identifiers (`phone_hash`, `address_hash`, `home_device_hash`) are never fed directly to ML classifiers. Instead, NetworkX bipartite connected components and time-aware payee cluster concentrations quantify ring coordination without leaking test labels.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
