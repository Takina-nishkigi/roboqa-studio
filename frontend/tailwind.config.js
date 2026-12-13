/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"IBM Plex Sans"', '"Inter"', "system-ui", "-apple-system", "sans-serif"],
        mono: ['"JetBrains Mono"', '"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        bench: {
          bg: "#F6F7F9",
          surface: "#FFFFFF",
          border: "#E2E6EC",
          ink: "#0F172A",
          muted: "#475569",
          subtle: "#64748B",
          accent: "#0D5BFF",
          accentHover: "#0A4AD6",
          action: "#EA580C",
        },
      },
    },
  },
  plugins: [],
};
