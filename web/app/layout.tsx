import type { ReactNode } from "react";
import "./globals.css";

export const metadata = {
  title: "Water Quality Assistant",
  description: "Predict water pH and ask questions about water quality",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
