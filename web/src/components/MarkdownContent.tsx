import { Fragment, useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { ExternalLink, X } from "lucide-react";

const BR_TAG_PATTERN = /<br\s*\/?>/i;
const BR_TAG_SPLIT = /<br\s*\/?>/gi;

function MarkdownImage({ src, alt }: { src?: string; alt?: string }) {
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    if (!zoomed) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setZoomed(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [zoomed]);

  if (!src) return null;
  const caption = alt?.trim() || "分析图表";

  return (
    <>
      <span className="my-3 block overflow-hidden rounded-xl border border-subtle bg-surface">
        <button
          type="button"
          onClick={() => setZoomed(true)}
          className="block w-full cursor-zoom-in overflow-hidden bg-surface-2/50"
        >
          <img
            src={src}
            alt={caption}
            loading="lazy"
            className="mx-auto max-h-[420px] w-full object-contain"
          />
        </button>
        <span className="flex items-center justify-between gap-2 border-t border-subtle px-3 py-2 text-xs text-muted">
          <span className="truncate">{caption}</span>
          <a
            href={src}
            target="_blank"
            rel="noreferrer"
            className="inline-flex shrink-0 items-center gap-1 text-accent transition-colors hover:text-accent-hover"
          >
            <span>原图</span>
            <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.5} />
          </a>
        </span>
      </span>

      {zoomed &&
        createPortal(
          <div
            role="dialog"
            aria-modal="true"
            aria-label={caption}
            onClick={() => setZoomed(false)}
            className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim-bg)] p-4"
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="popover-surface relative max-h-[90vh] max-w-[92vw] overflow-hidden rounded-xl"
            >
              <div className="flex items-center justify-between gap-3 border-b border-subtle px-4 py-3 text-xs">
                <span className="truncate font-medium text-primary">{caption}</span>
                <div className="flex shrink-0 items-center gap-2">
                  <a
                    href={src}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-accent hover:text-accent-hover"
                  >
                    <span>新窗口打开</span>
                    <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.5} />
                  </a>
                  <button
                    type="button"
                    onClick={() => setZoomed(false)}
                    aria-label="关闭预览"
                    className="rounded-lg p-1 text-muted transition-colors hover:bg-hover hover:text-primary"
                  >
                    <X className="h-4 w-4" strokeWidth={1.5} />
                  </button>
                </div>
              </div>
              <div className="max-h-[calc(90vh-48px)] overflow-auto bg-surface-2 p-3">
                <img
                  src={src}
                  alt={caption}
                  className="mx-auto max-h-[82vh] w-auto object-contain"
                />
              </div>
            </div>
          </div>,
          document.body,
        )}
    </>
  );
}

function renderInlineBreaks(children: ReactNode): ReactNode {
  if (typeof children === "string") {
    if (!BR_TAG_PATTERN.test(children)) return children;
    const parts = children.split(BR_TAG_SPLIT);
    return parts.map((part, idx) => (
      <Fragment key={idx}>
        {idx > 0 && <br />}
        {part}
      </Fragment>
    ));
  }
  if (Array.isArray(children)) {
    return children.map((child, idx) => <Fragment key={idx}>{renderInlineBreaks(child)}</Fragment>);
  }
  return children;
}

const MARKDOWN_COMPONENTS: Components = {
  h1: ({ children }) => (
    <h1 className="heading-tight mt-5 mb-2 border-b border-subtle pb-2 text-base font-semibold text-primary first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="heading-tight mt-4 mb-2 border-b border-subtle pb-1.5 text-sm font-semibold text-primary first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="heading-tight mt-4 mb-1.5 text-sm font-semibold text-accent first:mt-0">
      {children}
    </h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-3 mb-1 text-sm font-medium text-primary first:mt-0">{children}</h4>
  ),
  p: ({ children }) => (
    <p className="my-2 leading-[1.7] text-secondary first:mt-0 last:mb-0">{children}</p>
  ),
  strong: ({ children }) => <strong className="font-semibold text-primary">{children}</strong>,
  em: ({ children }) => <em className="not-italic font-medium text-primary">{children}</em>,
  ul: ({ children }) => (
    <ul className="my-2 list-disc space-y-1.5 pl-5 text-secondary marker:text-muted">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="my-2 list-decimal space-y-1.5 pl-5 text-secondary marker:text-muted">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="leading-[1.68]">{children}</li>,
  blockquote: ({ children }) => (
    <blockquote className="my-3 rounded-r-lg border-l-2 border-accent bg-surface-2 px-4 py-2.5 text-primary">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-4 border-subtle" />,
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="text-accent underline decoration-accent/40 underline-offset-2 transition-colors duration-150 hover:text-accent-hover hover:decoration-accent-hover"
    >
      {children}
    </a>
  ),
  img: ({ src, alt }) => <MarkdownImage src={src} alt={alt} />,
  code: ({ className, children }) => {
    const isBlock = Boolean(className && className.includes("language-"));
    if (isBlock) {
      return (
        <code className="font-mono block overflow-x-auto text-xs leading-relaxed text-primary">
          {children}
        </code>
      );
    }
    return (
      <code className="font-mono rounded border border-subtle bg-surface-2 px-1.5 py-0.5 text-xs text-primary">
        {children}
      </code>
    );
  },
  pre: ({ children }) => (
    <pre className="my-3 overflow-x-auto rounded-lg border border-subtle bg-surface-2 p-4">
      {children}
    </pre>
  ),
  table: ({ children }) => (
    <div className="my-3 overflow-x-auto rounded-lg border border-subtle bg-surface">
      <table className="w-full border-collapse text-sm leading-[1.65] tabular-nums">
        {children}
      </table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-surface-2 text-muted">{children}</thead>,
  tbody: ({ children }) => <tbody className="divide-y divide-subtle">{children}</tbody>,
  tr: ({ children }) => (
    <tr className="transition-colors duration-150 hover:bg-hover/60">{children}</tr>
  ),
  th: ({ children }) => (
    <th className="border-b border-subtle px-4 py-2.5 text-left text-xs font-medium whitespace-nowrap text-muted">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="px-4 py-2.5 align-top text-secondary first:min-w-[5.25em] first:font-medium first:text-primary">
      {renderInlineBreaks(children)}
    </td>
  ),
};

const SIZE_CLASS: Record<"default" | "sm" | "xs", string> = {
  default: "text-sm leading-[1.7]",
  sm: "text-xs leading-[1.65] [&_p]:my-1 [&_ul]:my-1 [&_ol]:my-1",
  xs: "text-xs leading-[1.6] [&_p]:my-1 [&_ul]:my-1 [&_ol]:my-1",
};

export function MarkdownContent({
  content,
  size = "default",
  className = "",
}: {
  content: string;
  size?: "default" | "sm" | "xs";
  className?: string;
}) {
  if (!content) return null;
  return (
    <div className={`selectable break-words ${SIZE_CLASS[size]} ${className}`}>
      <ReactMarkdown
        remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
        components={MARKDOWN_COMPONENTS}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
