import { useRef, useState } from 'react';
import { FileUp, Loader2 } from 'lucide-react';

interface DropZoneProps {
  onFilesSelected: (files: FileList | File[]) => void;
  isProcessing: boolean;
  compact?: boolean;
  error?: string | null;
}

export function DropZone({ onFilesSelected, isProcessing, compact = false, error }: DropZoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.currentTarget.contains(e.relatedTarget as Node)) return;
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFilesSelected(e.dataTransfer.files);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      onFilesSelected(e.target.files);
      e.target.value = '';
    }
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      role="button"
      tabIndex={0}
      aria-label="Trascina file qui o fai clic per caricare"
      className={`group cursor-pointer rounded-xl border border-dashed transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-slate-950 ${
        isDragging
          ? 'border-blue-600 bg-accent-soft dark:border-blue-400'
          : 'border-slate-300 bg-white hover:border-slate-400 hover:bg-slate-50/70 dark:border-slate-700 dark:bg-slate-900 dark:hover:border-slate-600 dark:hover:bg-slate-800/40'
      } ${compact ? 'px-5 py-4' : 'px-6 py-10'}`}
    >
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf,.txt,.csv,.json,.md,.log,.tsv,.png,.jpg,.jpeg,.webp,.gif,.bmp,.svg,.onnx"
        onChange={handleInputChange}
        className="sr-only"
      />

      <div className={`flex ${compact ? 'flex-row items-center justify-between gap-4' : 'flex-col items-center text-center gap-3'}`}>
        <div className={`flex items-center gap-3 ${compact ? 'min-w-0' : 'flex-col'}`}>
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-600 transition-colors group-hover:text-accent dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {isProcessing ? (
              <Loader2 className="h-4.5 w-4.5 animate-spin" />
            ) : (
              <FileUp className="h-4.5 w-4.5" />
            )}
          </div>
          <div className="min-w-0">
            <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
              {isProcessing
                ? 'Elaborazione locale dei file in corso…'
                : 'Trascina qui i file oppure seleziona dal dispositivo'}
            </p>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              PDF · Immagini (PNG, JPG, WebP) · Testo, CSV, JSON · Modelli .onnx personalizzati
            </p>
          </div>
        </div>

        <span className="inline-flex h-9 items-center whitespace-nowrap shrink-0 rounded-lg border border-slate-200 bg-slate-50 px-3.5 text-xs font-medium text-slate-700 transition-colors group-hover:border-slate-300 group-hover:bg-white dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:group-hover:bg-slate-700">
          Sfoglia file
        </span>
      </div>

      {error && (
        <p className="mt-3 text-xs font-medium text-red-600 dark:text-red-400" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
