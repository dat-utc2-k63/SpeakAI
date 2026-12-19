'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Database,
  Download,
  FileAudio2,
  Loader2,
  PencilLine,
  RefreshCw,
  Search,
} from 'lucide-react';
import { getAuthHeaders } from '@/lib/auth';
import {
  buildAdminAsrExportUrl,
  fetchAdminAsrDatasetPage,
  type AsrDatasetStats,
  type AsrTrainingSample,
} from '@/lib/admin';
import { PageHeader } from '@/components/ui/AnalyticsCharts';
import { Pagination } from '@/components/ui/Pagination';
import { useToast } from '@/components/ToastProvider';

const PAGE_SIZE = 15;

function formatDurationTotal(totalSec: number): string {
  const sec = Math.max(0, Math.round(totalSec));
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  if (mins < 60) return `${mins}p ${rem}s`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}g ${mins % 60}p`;
}

function formatDateTime(raw: string): string {
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function parseFilenameFromDisposition(header: string | null): string {
  if (!header) return 'speakai-asr-dataset.zip';
  const match = /filename="([^"]+)"/i.exec(header);
  return match?.[1] || 'speakai-asr-dataset.zip';
}

export function AdminAsrDatasetView() {
  const { showToast } = useToast();

  // Table & filter state
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState('');
  const [reviewedOnlyFilter, setReviewedOnlyFilter] = useState(false);
  const [editedFilter, setEditedFilter] = useState('');
  const [fromDate, setFromDate] = useState('');
  const [toDate, setToDate] = useState('');

  const [stats, setStats] = useState<AsrDatasetStats | null>(null);
  const [items, setItems] = useState<AsrTrainingSample[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const reqSeq = useRef(0);

  // Export panel state
  const [exportRole, setExportRole] = useState<'all' | 'student' | 'teacher'>('all');
  const [exportReviewedOnly, setExportReviewedOnly] = useState(false);
  const [exportOnlyEdited, setExportOnlyEdited] = useState(false);
  const [exportIncludeFullAudio, setExportIncludeFullAudio] = useState(false);
  const [exportFromDate, setExportFromDate] = useState('');
  const [exportToDate, setExportToDate] = useState('');
  const [downloading, setDownloading] = useState(false);

  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedSearch(search.trim());
      setPage(1);
    }, 300);
    return () => clearTimeout(t);
  }, [search]);

  const loadData = useCallback(async () => {
    const seq = ++reqSeq.current;
    setLoading(true);
    try {
      const res = await fetchAdminAsrDatasetPage({
        page,
        pageSize: PAGE_SIZE,
        role: roleFilter,
        reviewedOnly: reviewedOnlyFilter,
        edited: editedFilter,
        fromDate,
        toDate,
        search: debouncedSearch,
      });
      if (seq !== reqSeq.current) return;
      setStats(res.stats);
      setItems(res.items || []);
      setTotal(res.total || 0);
    } catch (err) {
      if (seq !== reqSeq.current) return;
      showToast(
        err instanceof Error ? err.message : 'Không thể tải dữ liệu ASR từ lịch sử chấm.',
        'danger',
      );
    } finally {
      if (seq === reqSeq.current) setLoading(false);
    }
  }, [page, roleFilter, reviewedOnlyFilter, editedFilter, fromDate, toDate, debouncedSearch, showToast]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleDownloadZip = async () => {
    setDownloading(true);
    try {
      const url = buildAdminAsrExportUrl({
        role: exportRole,
        reviewedOnly: exportReviewedOnly,
        onlyEdited: exportOnlyEdited,
        includeFullAudio: exportIncludeFullAudio,
        fromDate: exportFromDate,
        toDate: exportToDate,
      });
      const res = await fetch(url, {
        method: 'GET',
        headers: await getAuthHeaders('admin'),
      });
      if (!res.ok) {
        let message = 'Không thể tạo tệp ZIP dataset.';
        const ct = res.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
          const json = (await res.json().catch(() => ({}))) as { error?: string };
          if (json.error) message = json.error;
        }
        throw new Error(message);
      }

      const exportedCount = Number(res.headers.get('x-dataset-export-count') || 0);
      const filename = parseFilenameFromDisposition(res.headers.get('content-disposition'));
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 5000);

      showToast(
        exportedCount > 0
          ? `Đã tải xuống ${exportedCount} đoạn audio + metadata.jsonl (${filename}).`
          : `Đã tải xuống tệp ${filename}.`,
        'success',
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Lỗi tải xuống dataset.', 'danger');
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="HUẤN LUYỆN LẠI WHISPER"
        title="Dữ liệu Fine-tune ASR"
        subtitle="Đọc trực tiếp từ các buổi chấm 1-1 đã lưu (không nhân đôi bảng hay file audio). Tải xuống trọn bộ .zip gồm metadata.jsonl + audio/*.wav khi đủ dữ liệu."
        pill={<span>{stats?.totalSamples ?? 0} lượt audio</span>}
        action={
          <button
            type="button"
            onClick={loadData}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50 transition disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Làm mới
          </button>
        }
      />

      {/* 4 KPI Cards */}
      <div className="grid grid-cols-2 gap-3 sm:gap-4 xl:grid-cols-4">
        <div className="section-card flex items-center gap-3.5 !p-4">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
            <FileAudio2 className="h-5 w-5" />
          </div>
          <div>
            <div className="text-2xl font-extrabold text-slate-900 tabular-nums">
              {stats?.totalSamples ?? 0}
            </div>
            <div className="text-xs font-medium text-slate-500">
              Tổng lượt audio · {formatDurationTotal(stats?.totalDurationSec ?? 0)}
            </div>
          </div>
        </div>

        <div className="section-card flex items-center gap-3.5 !p-4">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-sky-50 text-sky-600">
            <CheckCircle2 className="h-5 w-5" />
          </div>
          <div>
            <div className="text-2xl font-extrabold text-sky-600 tabular-nums">
              {stats?.reviewedSamples ?? 0}
            </div>
            <div className="text-xs font-medium text-slate-500">
              Lượt đã qua duyệt transcript
            </div>
          </div>
        </div>

        <div className="section-card flex items-center gap-3.5 !p-4">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-emerald-50 text-emerald-600">
            <PencilLine className="h-5 w-5" />
          </div>
          <div>
            <div className="text-2xl font-extrabold text-emerald-600 tabular-nums">
              {stats?.editedCount ?? 0}
            </div>
            <div className="text-xs font-medium text-slate-500">
              Có sửa lỗi / {stats?.verifiedUnchangedCount ?? 0} giữ nguyên
            </div>
          </div>
        </div>

        <div className="section-card flex items-center gap-3.5 !p-4">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600">
            <Database className="h-5 w-5" />
          </div>
          <div>
            <div className="text-2xl font-extrabold text-indigo-600 tabular-nums">
              {stats?.assessmentCount ?? 0}
            </div>
            <div className="text-xs font-medium text-slate-500">
              Buổi đã lưu · {stats?.studentCount ?? 0} HS / {stats?.teacherCount ?? 0} GV
            </div>
          </div>
        </div>
      </div>

      {/* Export / Download Card */}
      <div className="section-card space-y-4 border-blue-200/80 bg-blue-50/40">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Tải xuống gói dữ liệu fine-tune (.zip)</h3>
            <p className="mt-0.5 text-xs text-slate-600">
              Xuất trực tiếp từ lịch sử chấm đã lưu gồm{' '}
              <code className="rounded bg-white px-1.5 py-0.5 text-[11px] font-semibold">metadata.jsonl</code>,{' '}
              <code className="rounded bg-white px-1.5 py-0.5 text-[11px] font-semibold">README.txt</code> và thư mục{' '}
              <code className="rounded bg-white px-1.5 py-0.5 text-[11px] font-semibold">audio/*.wav</code>.
            </p>
          </div>
          <button
            type="button"
            disabled={downloading || (stats?.totalSamples ?? 0) === 0}
            onClick={handleDownloadZip}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-slate-800 transition disabled:cursor-not-allowed disabled:opacity-45"
          >
            {downloading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Đang đóng gói ZIP...
              </>
            ) : (
              <>
                <Download className="h-4 w-4" />
                Tải xuống Dataset (.zip)
              </>
            )}
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <label className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600">Vai trò người nói</span>
            <select
              value={exportRole}
              onChange={(e) => setExportRole(e.target.value as 'all' | 'student' | 'teacher')}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="all">Tất cả (HS + GV)</option>
              <option value="student">Chỉ Học viên ({stats?.studentCount ?? 0})</option>
              <option value="teacher">Chỉ Giáo viên ({stats?.teacherCount ?? 0})</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600">Nguồn buổi chấm</span>
            <select
              value={exportReviewedOnly ? 'reviewed' : 'all'}
              onChange={(e) => setExportReviewedOnly(e.target.value === 'reviewed')}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="all">Tất cả buổi đã lưu</option>
              <option value="reviewed">Chỉ buổi đã duyệt ({stats?.reviewedSamples ?? 0})</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600">Loại lượt nói</span>
            <select
              value={exportOnlyEdited ? 'edited' : 'all'}
              onChange={(e) => setExportOnlyEdited(e.target.value === 'edited')}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="all">Toàn bộ lượt nói</option>
              <option value="edited">Chỉ lượt có sửa lỗi ({stats?.editedCount ?? 0})</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600">Từ ngày</span>
            <input
              type="date"
              value={exportFromDate}
              onChange={(e) => setExportFromDate(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            />
          </label>

          <label className="space-y-1">
            <span className="text-[11px] font-semibold text-slate-600">Đến ngày</span>
            <input
              type="date"
              value={exportToDate}
              onChange={(e) => setExportToDate(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            />
          </label>
        </div>

        <label className="flex w-fit cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700">
          <input
            type="checkbox"
            checked={exportIncludeFullAudio}
            onChange={(e) => setExportIncludeFullAudio(e.target.checked)}
            className="h-4 w-4 rounded accent-blue-600"
          />
          <span>Kèm file audio gốc toàn buổi hội thoại (full_audio/)</span>
        </label>
      </div>

      {/* Filters & Table */}
      <div className="section-card space-y-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
          <div className="relative md:col-span-4">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Tìm theo transcript, học viên, tên buổi chấm..."
              className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
            />
          </div>

          <div className="md:col-span-2">
            <select
              value={roleFilter}
              onChange={(e) => {
                setRoleFilter(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="">Tất cả vai trò</option>
              <option value="student">Học viên</option>
              <option value="teacher">Giáo viên</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <select
              value={reviewedOnlyFilter ? 'reviewed' : ''}
              onChange={(e) => {
                setReviewedOnlyFilter(e.target.value === 'reviewed');
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="">Tất cả buổi lưu</option>
              <option value="reviewed">Đã duyệt transcript</option>
            </select>
          </div>

          <div className="md:col-span-2">
            <select
              value={editedFilter}
              onChange={(e) => {
                setEditedFilter(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="">Mọi lượt nói</option>
              <option value="true">Đã sửa transcript</option>
              <option value="false">Giữ nguyên</option>
            </select>
          </div>

          <div className="flex items-center gap-1.5 md:col-span-2">
            <input
              type="date"
              value={fromDate}
              onChange={(e) => {
                setFromDate(e.target.value);
                setPage(1);
              }}
              title="Từ ngày"
              className="w-1/2 rounded-lg border border-slate-200 bg-white px-1.5 py-2 text-[11px] text-slate-800 focus:border-blue-600 focus:outline-none"
            />
            <input
              type="date"
              value={toDate}
              onChange={(e) => {
                setToDate(e.target.value);
                setPage(1);
              }}
              title="Đến ngày"
              className="w-1/2 rounded-lg border border-slate-200 bg-white px-1.5 py-2 text-[11px] text-slate-800 focus:border-blue-600 focus:outline-none"
            />
          </div>
        </div>

        <div className="overflow-x-auto rounded-xl border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-3 py-2.5">#</th>
                <th className="px-3 py-2.5">Audio</th>
                <th className="px-3 py-2.5">Người nói</th>
                <th className="px-3 py-2.5">Transcript (sau duyệt)</th>
                <th className="px-3 py-2.5">Trạng thái</th>
                <th className="px-3 py-2.5">Buổi chấm &amp; Ngày lưu</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {loading && items.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-slate-500">
                    <Loader2 className="mx-auto mb-2 h-5 w-5 animate-spin text-blue-600" />
                    Đang tải dữ liệu...
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-slate-500">
                    Chưa có lượt audio nào trong các buổi chấm đã lưu khớp bộ lọc.
                  </td>
                </tr>
              ) : (
                items.map((row, idx) => (
                  <tr key={row.id} className="hover:bg-slate-50/70">
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">
                      {(page - 1) * PAGE_SIZE + idx + 1}
                    </td>
                    <td className="px-3 py-2.5">
                      <audio controls preload="none" src={row.audio_url} className="h-8 w-44" />
                    </td>
                    <td className="px-3 py-2.5 align-top">
                      <div className="flex flex-col gap-1">
                        <span
                          className={`inline-flex w-fit items-center rounded-md border px-2 py-0.5 text-[11px] font-semibold ${
                            row.role === 'teacher'
                              ? 'border-blue-200 bg-blue-50 text-blue-700'
                              : 'border-emerald-200 bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {row.role === 'teacher' ? 'Giáo viên' : 'Học viên'}
                        </span>
                        {row.student_name && (
                          <span className="text-[11px] font-medium text-slate-700">{row.student_name}</span>
                        )}
                        <span className="font-mono text-[10px] text-slate-400">
                          {row.duration_sec.toFixed(1)}s
                        </span>
                      </div>
                    </td>
                    <td className="max-w-md px-3 py-2.5 align-top">
                      {row.was_edited && row.asr_before && (
                        <div className="mb-0.5 text-[11px] text-slate-400 line-through">
                          {row.asr_before}
                        </div>
                      )}
                      <div className="font-medium text-slate-900">{row.human_after}</div>
                      {row.teacher_prompt && (
                        <div className="mt-1 text-[11px] text-slate-500">
                          <span className="font-semibold">Câu hỏi:</span> {row.teacher_prompt}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 align-top">
                      <div className="flex flex-col gap-1">
                        <span
                          className={`inline-flex w-fit items-center rounded-md border px-2 py-0.5 text-[10px] font-semibold ${
                            row.was_edited
                              ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                              : 'border-slate-200 bg-slate-50 text-slate-600'
                          }`}
                        >
                          {row.was_edited ? 'Đã sửa' : 'Giữ nguyên'}
                        </span>
                        {row.transcript_reviewed && (
                          <span className="inline-flex w-fit items-center gap-1 rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 text-[10px] font-semibold text-sky-700">
                            <CheckCircle2 className="h-3 w-3" /> Đã duyệt
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 align-top text-[11px] text-slate-500">
                      <div className="max-w-[180px] truncate font-medium text-slate-700">
                        {row.assessment_title || 'Hội thoại 1-1'}
                      </div>
                      <div>{formatDateTime(row.created_at)}</div>
                      {row.teacher_name && (
                        <div className="mt-0.5 text-[10px] text-slate-400">GV: {row.teacher_name}</div>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <Pagination
          page={page}
          pageSize={PAGE_SIZE}
          totalCount={total}
          itemLabel="lượt audio"
          onPageChange={setPage}
        />
      </div>
    </div>
  );
}
