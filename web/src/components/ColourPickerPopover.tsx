import { useEffect, useRef } from 'react';
import {
  MANUAL_SWATCHES,
  formatStudioGradient,
  type ThemeId,
} from '../theme/palettes';

interface ColourPickerPopoverProps {
  open: boolean;
  themeId: ThemeId;
  onSelectTheme: (id: ThemeId) => void;
  onClose: () => void;
  anchorRef: React.RefObject<HTMLButtonElement | null>;
}

/**
 * Minimal iOS Memoji-inspired Background Colour Picker popover.
 * Uses subtle translucent blur exclusively on this transient popover.
 */
export function ColourPickerPopover({
  open,
  themeId,
  onSelectTheme,
  onClose,
  anchorRef,
}: ColourPickerPopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (popoverRef.current?.contains(target)) return;
      if (anchorRef.current?.contains(target)) return;
      onClose();
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };

    window.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown, true);
    return () => {
      window.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown, true);
    };
  }, [anchorRef, onClose, open]);

  if (!open) return null;

  return (
    <div
      ref={popoverRef}
      className="colour-popover"
      role="dialog"
      aria-label="Memoji background colour picker"
    >
      <button
        type="button"
        className={`auto-pill-btn ${themeId === 'auto' ? 'is-active' : ''}`}
        onClick={() => onSelectTheme('auto')}
      >
        <span className="auto-pill-label">Auto (Reactive)</span>
        {themeId === 'auto' && <span className="auto-pill-dot" aria-hidden="true" />}
      </button>

      <div className="swatch-grid" role="listbox" aria-label="Background gradients">
        {MANUAL_SWATCHES.map((swatch) => {
          const active = themeId === swatch.id;
          return (
            <button
              key={swatch.id}
              type="button"
              role="option"
              aria-selected={active}
              aria-label={swatch.label}
              title={swatch.label}
              className={`swatch-btn ${active ? 'is-active' : ''}`}
              style={{ background: formatStudioGradient(swatch.gradient) }}
              onClick={() => onSelectTheme(swatch.id)}
            />
          );
        })}
      </div>
    </div>
  );
}
