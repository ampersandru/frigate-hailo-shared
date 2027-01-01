import { defineConfig } from "vitest/config";
import { fileURLToPath } from "node:url";

export default defineConfig({
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  test: {
    environment: "jsdom",
    include: [
      "src/components/config-form/theme/fields/HailoMpsFields.test.tsx",
      "src/components/config-form/theme/fields/ModelsField.hailo.test.tsx",
      "src/components/overlay/DetectorInfoDialog.test.tsx",
    ],
  },
});
