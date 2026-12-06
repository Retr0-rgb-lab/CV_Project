import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DeskCheck — desk change detection",
  description:
    "Compare a before photo and an after photo of the same desk and report added, removed, moved, and unchanged objects.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-100 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
