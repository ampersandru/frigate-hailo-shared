import type { SectionConfigOverrides } from "./types";

const classification: SectionConfigOverrides = {
  base: {
    sectionDocs: "/configuration/custom_classification/object_classification",
    restartRequired: ["bird.enabled", "bird.hailo"],
    hiddenFields: ["custom"],
    advancedFields: [],
    uiSchema: { bird: { "ui:field": "SharedHailoBirdField" } },
  },
};

export default classification;
