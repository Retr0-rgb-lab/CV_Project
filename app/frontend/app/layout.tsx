import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DeskCheck — 桌面变化检测",
  description: "对比同一机位的前后两张桌面照片，报告物体变化（新增 / 移除 / 移动 / 不变）",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen bg-slate-100 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
