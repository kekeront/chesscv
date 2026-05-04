export interface Detection {
  label: string;
  score: number;
  box_xyxy: [number, number, number, number];
}

export interface MoveRecord {
  ply: number;
  san: string;
  uci: string;
  fen_after: string;
  timestamp_s: number;
  frame_index: number;
}

export interface PositionUpdate {
  job_id: string;
  frame_index: number;
  timestamp_s: number;
  fen: string;
  board_detected: boolean;
  detections: Detection[];
  annotated_b64: string | null;
  // Game-state additions (legal-move-validated authoritative state).
  game_fen?: string;
  game_ply?: number;
  game_started?: boolean;
  new_move?: MoveRecord | null;
}

export interface JobCreated {
  job_id: string;
  filename: string;
  bytes: number;
}

export interface JobStatus {
  job_id: string;
  state: "pending" | "running" | "completed" | "failed";
  frames_processed: number;
  frames_total: number | null;
  fps: number | null;
  error: string | null;
}

export interface DoneEvent {
  job_id: string;
  state: string;
  error: string | null;
}

export interface GameSnapshot {
  ply: number;
  fen: string;
  moves: MoveRecord[];
  is_game_over: boolean;
  result: string;
  started: boolean;
}
