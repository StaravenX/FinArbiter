import { useTheme, type ThemeMode } from "@/lib/theme";

interface BrandLogoProps {
  size?: number;
  theme?: ThemeMode;
  className?: string;
}

/** FinArbiter 扁平化品牌徽标（天平与多空砝码），跟随浅色/深色主题。 */
export function BrandLogo({ size = 28, theme, className = "" }: BrandLogoProps) {
  const { theme: activeTheme } = useTheme();
  const mode = theme ?? activeTheme;
  const isDark = mode === "dark";

  const tileFill = isDark ? "#19191B" : "#FFFFFF";
  const tileStroke = isDark ? "rgba(237, 237, 237, 0.14)" : "rgba(23, 23, 23, 0.12)";
  const pillarFill = isDark ? "#EDEDED" : "#171717";
  const beamStroke = isDark ? "#A1A1A6" : "#525252";
  const bullFill = isDark ? "#E5484D" : "#DC2626";
  const bearFill = isDark ? "#4CC38A" : "#16A34A";

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      width={size}
      height={size}
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect x="2" y="2" width="60" height="60" rx="14" fill={tileFill} />
      <rect x="2.5" y="2.5" width="59" height="59" rx="13.5" stroke={tileStroke} strokeWidth="1.5" />

      {/* 左侧空方影线与实体 */}
      <line x1="17" y1="19" x2="17" y2="39" stroke={bearFill} strokeWidth="2.5" strokeLinecap="round" />
      <rect x="12.5" y="24" width="9" height="10" rx="1.5" fill={bearFill} />

      {/* 右侧多方影线与实体 */}
      <line x1="47" y1="22" x2="47" y2="44" stroke={bullFill} strokeWidth="2.5" strokeLinecap="round" />
      <rect x="42.5" y="27" width="9" height="12" rx="1.5" fill={bullFill} />

      {/* 中轴支柱与底座 */}
      <rect x="30.25" y="13" width="3.5" height="35" rx="1.5" fill={pillarFill} />
      <rect x="22" y="48" width="20" height="3.5" rx="1.5" fill={pillarFill} />

      {/* 天平横梁与支点 */}
      <path d="M16 19L48 22.5" stroke={beamStroke} strokeWidth="2.8" strokeLinecap="round" />
      <path d="M32 15.5L36.5 20.5L32 25.5L27.5 20.5Z" fill={pillarFill} />
    </svg>
  );
}
