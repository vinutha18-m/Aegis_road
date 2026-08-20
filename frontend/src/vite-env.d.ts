/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the FastAPI server, e.g. https://aegisroad-api.onrender.com */
  readonly VITE_BACKEND_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
