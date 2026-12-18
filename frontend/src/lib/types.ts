export type HealthResponse = {
  status: string;
  model_loaded: boolean;
  model_source: string | null;
  model_uri: string | null;
  registered_model: string | null;
  alias: string | null;
  version: string | null;
  feature_set_version: string;
  default_threshold: number;
};

export type PredictResponse = {
  at_risk: boolean;
  predicted_class: number;
  probability: number;
  threshold: number;
  feature_set_version: string;
  model_version: string;
  requires_human_review: boolean;
  limitations: string;
};

export type StudentFeaturePayload = {
  school: string;
  sex: string;
  age: number;
  address: string;
  famsize: string;
  Pstatus: string;
  Medu: number;
  Fedu: number;
  Mjob: string;
  Fjob: string;
  reason: string;
  guardian: string;
  traveltime: number;
  studytime: number;
  failures: number;
  schoolsup: string;
  famsup: string;
  paid: string;
  activities: string;
  nursery: string;
  higher: string;
  internet: string;
  romantic: string;
  famrel: number;
  freetime: number;
  goout: number;
  Dalc: number;
  Walc: number;
  health: number;
  absences: number;
  threshold?: number | null;
};
