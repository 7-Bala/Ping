import { StrictMode, Suspense, lazy } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './index.css';

// STRICT camera-free isolation: TrainingStudio (and @mediapipe/tasks-vision) is NEVER
// imported or bundled into the initial `/` chunk; loaded lazily ONLY when `?studio=1`.
const isStudio =
  typeof window !== 'undefined' &&
  new URLSearchParams(window.location.search).get('studio') === '1';

const LazyTrainingStudio = lazy(() => import('./studio/TrainingStudio'));

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Root element #root not found');
}

createRoot(rootEl).render(
  <StrictMode>
    {isStudio ? (
      <Suspense fallback={null}>
        <LazyTrainingStudio />
      </Suspense>
    ) : (
      <App />
    )}
  </StrictMode>,
);
