import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  CLADLiveEngine,
  ChatbotAnswers,
  ModuleName,
  TransactionContext,
  UserOverrideAction,
  evaluateChatbot,
} from './server/cladEngine.ts';

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '1mb' }));

  const engine = new CLADLiveEngine();

  const validateTransaction = (tx: unknown): tx is TransactionContext => {
    if (!tx || typeof tx !== 'object') return false;
    const t = tx as Partial<TransactionContext>;
    return (
      typeof t.transaction_id === 'string' &&
      t.transaction_id.length > 0 &&
      typeof t.user_id === 'string' &&
      t.user_id.length > 0 &&
      typeof t.payee_id === 'string' &&
      t.payee_id.length > 0 &&
      typeof t.amount === 'number' &&
      Number.isFinite(t.amount) &&
      t.amount > 0
    );
  };

  // Health endpoints
  const healthHandler = (_req: express.Request, res: express.Response) => {
    res.json({
      status: 'ok',
      service: 'clad-live-backend',
      modules: {
        APP: true,
        ATO: true,
        SYNTHETIC_ID: true,
        UNIFIED_STACKER: true,
      },
      never_auto_block: true,
    });
  };
  app.get('/api/health', healthHandler);
  app.get('/health', healthHandler);

  // Individual module scoring
  const scoreSingleHandler = (req: express.Request, res: express.Response) => {
    const { module, transaction } = req.body || {};
    if (!['APP', 'ATO', 'SYNTHETIC_ID'].includes(module)) {
      return res.status(400).json({ error: 'Invalid module. Must be APP, ATO, or SYNTHETIC_ID.' });
    }
    if (!validateTransaction(transaction)) {
      return res.status(400).json({ error: 'Invalid transaction payload. Positive amount and IDs required.' });
    }
    return res.json(engine.scoreSingle(module as ModuleName, transaction));
  };
  app.post('/api/score', scoreSingleHandler);
  app.post('/score', scoreSingleHandler);

  // Unified scoring across all 3 modules + Decision Gate + Audit log
  const scoreAllHandler = (req: express.Request, res: express.Response) => {
    const { transaction, simulate_failed_modules } = req.body || {};
    if (!validateTransaction(transaction)) {
      return res.status(400).json({ error: 'Invalid transaction payload. Positive amount and IDs required.' });
    }
    const failed = Array.isArray(simulate_failed_modules)
      ? (simulate_failed_modules.filter((m) => ['APP', 'ATO', 'SYNTHETIC_ID'].includes(m)) as ModuleName[])
      : [];
    return res.json(engine.scoreAll(transaction, failed));
  };
  app.post('/api/score_all', scoreAllHandler);
  app.post('/score_all', scoreAllHandler);

  // Consent-based APP chatbot evaluation
  app.post('/api/chatbot/evaluate', (req: express.Request, res: express.Response) => {
    const answers = req.body as ChatbotAnswers;
    res.json({
      privacy_notice: 'Only explicit opt-in responses are evaluated. Call audio and SMS contents are never collected or stored.',
      ...evaluateChatbot(answers),
    });
  });

  // Override / user confirm or cancel decision
  app.post('/api/audit/:predictionId/decision', (req: express.Request, res: express.Response) => {
    const { predictionId } = req.params;
    const { action, notes } = req.body || {};
    if (!['CONFIRMED', 'CANCELLED'].includes(action)) {
      return res.status(400).json({ error: 'Action must be CONFIRMED or CANCELLED.' });
    }
    const updated = engine.recordOverride(predictionId, action as UserOverrideAction, notes);
    if (!updated) {
      return res.status(404).json({ error: `Prediction ${predictionId} not found.` });
    }
    return res.json({ status: 'recorded', event: updated });
  });

  // Audit logs
  app.get('/api/audit', (req: express.Request, res: express.Response) => {
    const limit = Math.min(250, Math.max(1, Number(req.query.limit) || 100));
    const events = engine.getAuditEvents(limit);
    res.json({ count: events.length, events });
  });

  // Dashboard metrics, trends, graph clusters, and evaluation summary
  app.get('/api/dashboard', (_req: express.Request, res: express.Response) => {
    res.json(engine.getDashboardData());
  });

  // Preset scenarios drawn from test split
  app.get('/api/scenarios', (_req: express.Request, res: express.Response) => {
    res.json({ scenarios: engine.getScenarios() });
  });

  // Project zip archive download
  app.get('/api/download-zip', (_req: express.Request, res: express.Response) => {
    const zipPath = path.resolve(process.cwd(), 'public/CLAD_project.zip');
    if (!fs.existsSync(zipPath)) {
      return res.status(404).json({ error: 'Project archive not found.' });
    }
    return res.download(zipPath, 'CLAD_project.zip');
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`CLAD server listening on http://localhost:${PORT}`);
  });
}

startServer();
