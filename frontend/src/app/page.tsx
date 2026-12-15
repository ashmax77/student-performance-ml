"use client";

import { useState } from "react";

import { PredictForm } from "@/components/PredictForm";
import type { StudentFeaturePayload } from "@/lib/types";

export default function HomePage() {
  const [lastPayload, setLastPayload] = useState<StudentFeaturePayload | null>(null);

  return (
    <main>
      <section className="hero-copy">
        <p>
          Enter student attributes available before grades. Engineered v1 features
          are computed by the FastAPI service — G1/G2/G3 are blocked.
        </p>
      </section>
      <PredictForm
        onSubmit={(payload) => {
          setLastPayload(payload);
        }}
      />
      {lastPayload ? (
        <p className="placeholder" style={{ marginTop: "1rem" }}>
          Form ready ({Object.keys(lastPayload).length} fields). Result view lands next.
        </p>
      ) : null}
    </main>
  );
}
