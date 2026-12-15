export type User = { id: number; username: string; role: "viewer" | "operator" | "admin"; is_active: boolean };
export type Job = {
  id: string; type: string; status: string; progress: number; message: string | null; params: any; result: any;
  error: string | null; created_by: string | null; created_at: string; started_at: string | null; finished_at: string | null;
};
export type SpecSummary = {
  id: number; version: string; status: "draft" | "approved" | "superseded"; sha256: string; source_note: string | null;
  created_by: string | null; created_at: string; approved_by: string | null; approved_at: string | null;
  class_count: number; ambiguity_count: number;
};
export type Category = { id: number; name: string };
export type CompatClass = {
  id: string; geometry: string; support: "supported" | "image_space_only" | "unsupported" | "unknown"; reason: string;
  suggested_category: Category | null; confirmed_category: Category | null;
};
export type Compat = {
  task_type: string | null; spec_version: string; spec_approved: boolean; spec_status: string; classes: CompatClass[];
  counts: Record<string, number>; unmapped_categories: Category[]; warnings: string[]; blockers: string[]; upload_ready: boolean;
};
export type DatasetDetails = {
  identifier: string; task_type: string | null; samples_count: number | null; enable_object_linking: boolean | null;
  categories: Category[]; attribute_names: string[]; labelsets: { name: string; is_groundtruth: boolean | null }[];
};
export type DocSummary = {
  id: number; original_name: string; ext: string; size_bytes: number; sha256: string; uploaded_by: string | null;
  created_at: string; extraction: any;
};
