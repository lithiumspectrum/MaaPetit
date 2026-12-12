import { useEffect, useMemo } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { useShallow } from 'zustand/react/shallow';

import { useFishingStore } from '@/services/fishingService';
import { useAppStore } from '@/stores/appStore';
import type { TaskRunStatus } from '@/stores/types';
import type { FishingOverlayShowMode } from '@/types/config';
import type { Instance, ProjectInterface, SelectedTask } from '@/types/interface';
import { isTauri } from '@/utils/paths';
import { loggers } from '@/utils/logger';

const FISHING_TASK_ENTRIES = new Set([
  'MaaPetit_Fishing',
  'MaaPetit_CoastalFishing',
  'MaaPetit_Pond',
  'MaaPetit_BazaarBridgeFishing',
]);

type QuickFishingStatus = 'idle' | 'starting' | 'fishing' | 'stopping';

function isFishingTask(
  task: Pick<SelectedTask, 'taskName' | 'customName'>,
  taskEntriesByName: ReadonlyMap<string, string>,
): boolean {
  const entry = taskEntriesByName.get(task.taskName) ?? '';
  return (
    FISHING_TASK_ENTRIES.has(entry) ||
    /fishing/i.test(task.taskName) ||
    /钓鱼/.test(task.customName ?? '')
  );
}

/**
 * 判断当前是否处于自动钓鱼挂机流程中。
 *
 * 不把「常驻辅助 → 自动提竿」算作钓鱼挂机：常驻辅助开关在退出钓鱼甚至关闭游戏后仍保持开启，
 * 若计入会导致「仅钓鱼挂机时显示」无法自动隐藏、且悬浮窗抬头一直停在「挂机中」。
 */
export function isFishingOverlayActive(params: {
  quickFishingStatus: QuickFishingStatus;
  instances: ReadonlyArray<Pick<Instance, 'id' | 'isRunning' | 'selectedTasks'>>;
  instanceTaskRunStatus?: Readonly<Record<string, Readonly<Record<string, TaskRunStatus>> | undefined>>;
  projectInterface: Pick<ProjectInterface, 'task'> | null | undefined;
}): boolean {
  const { quickFishingStatus, instances, instanceTaskRunStatus, projectInterface } = params;

  if (quickFishingStatus === 'starting' || quickFishingStatus === 'fishing') {
    return true;
  }

  const taskEntriesByName = new Map<string, string>();
  for (const def of projectInterface?.task ?? []) {
    taskEntriesByName.set(def.name, def.entry);
  }

  for (const inst of instances) {
    if (!inst.isRunning) continue;

    const statuses = instanceTaskRunStatus?.[inst.id];
    if (statuses && Object.keys(statuses).length > 0) {
      const runningTasks = inst.selectedTasks.filter((task) => statuses[task.id] === 'running');
      if (runningTasks.length > 0) {
        if (runningTasks.some((task) => isFishingTask(task, taskEntriesByName))) {
          return true;
        }
        continue;
      }

      const nextPendingTask = inst.selectedTasks.find((task) => statuses[task.id] === 'pending');
      if (nextPendingTask && isFishingTask(nextPendingTask, taskEntriesByName)) {
        return true;
      }
      continue;
    }

    // 首次点击开始后后端状态尚未回推前，以队列首个启用任务为准
    const firstEnabledTask = inst.selectedTasks.find((task) => task.enabled);
    if (firstEnabledTask && isFishingTask(firstEnabledTask, taskEntriesByName)) {
      return true;
    }
  }

  return false;
}

export function shouldShowFishingOverlay(
  enabled: boolean,
  showMode: FishingOverlayShowMode,
  fishingActive: boolean,
): boolean {
  return enabled && (showMode === 'always' || fishingActive);
}

/**
 * 在桌面端主窗口中同步钓鱼数据悬浮窗的开关、显示时机、交互状态与自由拖动位置回写。
 */
export function useFishingOverlaySync(ready: boolean) {
  const {
    fishingOverlay,
    setFishingOverlay,
    instances,
    instanceTaskRunStatus,
    projectInterface,
    language,
  } = useAppStore(
    useShallow((state) => ({
      fishingOverlay: state.fishingOverlay,
      setFishingOverlay: state.setFishingOverlay,
      instances: state.instances,
      instanceTaskRunStatus: state.instanceTaskRunStatus,
      projectInterface: state.projectInterface,
      language: state.language,
    })),
  );

  const quickFishingStatus = useFishingStore((state) => state.status);

  const fishingActive = useMemo(
    () =>
      isFishingOverlayActive({
        quickFishingStatus,
        instances,
        instanceTaskRunStatus,
        projectInterface,
      }),
    [quickFishingStatus, instances, instanceTaskRunStatus, projectInterface],
  );

  // 监听悬浮窗内的交互回写（拖动位置、点击抬头展开/收起、切换穿透锁定）
  useEffect(() => {
    if (!isTauri() || !ready) return;
    let disposed = false;
    const unlisteners: Array<() => void> = [];

    void listen<{ position?: string; customX?: number; customY?: number }>(
      'fishing-overlay-position-changed',
      (event) => {
        if (disposed || !event.payload) return;
        const { customX, customY } = event.payload;
        if (typeof customX === 'number' && typeof customY === 'number') {
          setFishingOverlay({
            position: 'custom',
            customX: Math.round(customX),
            customY: Math.round(customY),
          });
        }
      },
    ).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{ collapsed?: boolean }>('fishing-overlay-collapsed-changed', (event) => {
      if (disposed || typeof event.payload?.collapsed !== 'boolean') return;
      setFishingOverlay({ collapsed: event.payload.collapsed });
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    void listen<{ clickThroughLocked?: boolean }>('fishing-overlay-lock-changed', (event) => {
      if (disposed || typeof event.payload?.clickThroughLocked !== 'boolean') return;
      setFishingOverlay({ clickThroughLocked: event.payload.clickThroughLocked });
    }).then((fn) => {
      if (disposed) fn();
      else unlisteners.push(fn);
    });

    return () => {
      disposed = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [ready, setFishingOverlay]);

  // 同步最新配置与显示态到 Rust 悬浮窗控制器
  useEffect(() => {
    if (!isTauri() || !ready) return;
    const visible = shouldShowFishingOverlay(
      fishingOverlay.enabled,
      fishingOverlay.showMode,
      fishingActive,
    );

    void invoke('sync_fishing_overlay', {
      options: {
        enabled: fishingOverlay.enabled,
        visible,
        position: fishingOverlay.position,
        customX: fishingOverlay.customX ?? null,
        customY: fishingOverlay.customY ?? null,
        collapsed: fishingOverlay.collapsed,
        clickThroughLocked: fishingOverlay.clickThroughLocked,
        opacity: fishingOverlay.opacity / 100,
        headerHeight: 36,
        fishingActive,
        language,
      },
    }).catch((err) => {
      loggers.app.warn('同步钓鱼数据悬浮窗失败:', err);
    });
  }, [ready, fishingOverlay, fishingActive, language]);
}
