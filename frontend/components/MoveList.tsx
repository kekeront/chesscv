import type { MoveRecord } from "@/lib/types";

interface MoveListProps {
  moves: MoveRecord[];
  onSelect?: (move: MoveRecord) => void;
}

export function MoveList({ moves, onSelect }: MoveListProps) {
  if (moves.length === 0) {
    return (
      <div className="rounded-lg border border-neutral-800 bg-neutral-950 p-4">
        <h3 className="mb-2 text-sm font-medium text-neutral-300">Move list</h3>
        <p className="text-xs text-neutral-500">No moves recorded yet.</p>
      </div>
    );
  }

  // Pair into white/black rows: 1. e4 e5  2. Nf3 Nc6 ...
  const rows: { number: number; white: MoveRecord; black?: MoveRecord }[] = [];
  for (let i = 0; i < moves.length; i += 2) {
    rows.push({
      number: i / 2 + 1,
      white: moves[i],
      black: moves[i + 1],
    });
  }

  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-950 p-4">
      <h3 className="mb-3 text-sm font-medium text-neutral-300">
        Move list <span className="text-neutral-500">({moves.length} plies)</span>
      </h3>
      <div className="max-h-64 overflow-y-auto font-mono text-xs">
        <table className="w-full">
          <tbody>
            {rows.map(({ number, white, black }) => (
              <tr key={number} className="hover:bg-neutral-900">
                <td className="w-8 py-1 pr-2 text-right text-neutral-500">{number}.</td>
                <td className="px-2 py-1">
                  <button
                    type="button"
                    onClick={() => onSelect?.(white)}
                    className="text-neutral-200 hover:text-emerald-400"
                  >
                    {white.san}
                  </button>
                </td>
                <td className="px-2 py-1">
                  {black && (
                    <button
                      type="button"
                      onClick={() => onSelect?.(black)}
                      className="text-neutral-200 hover:text-emerald-400"
                    >
                      {black.san}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
