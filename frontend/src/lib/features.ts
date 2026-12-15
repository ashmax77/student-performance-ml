/** v1 base features accepted by FastAPI POST /predict (no G1/G2/G3). */

export type FieldKind = "text" | "number" | "select";

export type FeatureField = {
  name: keyof import("./types").StudentFeaturePayload;
  label: string;
  kind: FieldKind;
  options?: string[];
  min?: number;
  max?: number;
  step?: number;
};

export const FEATURE_FIELDS: FeatureField[] = [
  { name: "school", label: "School", kind: "select", options: ["GP", "MS"] },
  { name: "sex", label: "Sex", kind: "select", options: ["F", "M"] },
  { name: "age", label: "Age", kind: "number", min: 15, max: 22 },
  { name: "address", label: "Address", kind: "select", options: ["U", "R"] },
  { name: "famsize", label: "Family size", kind: "select", options: ["LE3", "GT3"] },
  { name: "Pstatus", label: "Parent status", kind: "select", options: ["T", "A"] },
  { name: "Medu", label: "Mother education", kind: "number", min: 0, max: 4 },
  { name: "Fedu", label: "Father education", kind: "number", min: 0, max: 4 },
  {
    name: "Mjob",
    label: "Mother job",
    kind: "select",
    options: ["teacher", "health", "services", "at_home", "other"],
  },
  {
    name: "Fjob",
    label: "Father job",
    kind: "select",
    options: ["teacher", "health", "services", "at_home", "other"],
  },
  {
    name: "reason",
    label: "School reason",
    kind: "select",
    options: ["home", "reputation", "course", "other"],
  },
  {
    name: "guardian",
    label: "Guardian",
    kind: "select",
    options: ["mother", "father", "other"],
  },
  { name: "traveltime", label: "Travel time", kind: "number", min: 1, max: 4 },
  { name: "studytime", label: "Study time", kind: "number", min: 1, max: 4 },
  { name: "failures", label: "Past failures", kind: "number", min: 0, max: 4 },
  { name: "schoolsup", label: "School support", kind: "select", options: ["yes", "no"] },
  { name: "famsup", label: "Family support", kind: "select", options: ["yes", "no"] },
  { name: "paid", label: "Paid classes", kind: "select", options: ["yes", "no"] },
  { name: "activities", label: "Activities", kind: "select", options: ["yes", "no"] },
  { name: "nursery", label: "Nursery", kind: "select", options: ["yes", "no"] },
  { name: "higher", label: "Wants higher ed", kind: "select", options: ["yes", "no"] },
  { name: "internet", label: "Internet", kind: "select", options: ["yes", "no"] },
  { name: "romantic", label: "Romantic", kind: "select", options: ["yes", "no"] },
  { name: "famrel", label: "Family relations", kind: "number", min: 1, max: 5 },
  { name: "freetime", label: "Free time", kind: "number", min: 1, max: 5 },
  { name: "goout", label: "Going out", kind: "number", min: 1, max: 5 },
  { name: "Dalc", label: "Workday alcohol", kind: "number", min: 1, max: 5 },
  { name: "Walc", label: "Weekend alcohol", kind: "number", min: 1, max: 5 },
  { name: "health", label: "Health", kind: "number", min: 1, max: 5 },
  { name: "absences", label: "Absences", kind: "number", min: 0, max: 93 },
];

export const DEFAULT_FEATURES: Record<string, string | number> = {
  school: "GP",
  sex: "F",
  age: 17,
  address: "U",
  famsize: "GT3",
  Pstatus: "T",
  Medu: 2,
  Fedu: 2,
  Mjob: "other",
  Fjob: "other",
  reason: "course",
  guardian: "mother",
  traveltime: 1,
  studytime: 2,
  failures: 0,
  schoolsup: "no",
  famsup: "yes",
  paid: "no",
  activities: "yes",
  nursery: "yes",
  higher: "yes",
  internet: "yes",
  romantic: "no",
  famrel: 4,
  freetime: 3,
  goout: 3,
  Dalc: 1,
  Walc: 1,
  health: 4,
  absences: 4,
};

export const DEFAULT_THRESHOLD = 0.45;
