import { describe, expect, it } from 'vitest';

import {
  isFishingOverlayActive,
  shouldShowFishingOverlay,
} from '@/hooks/useFishingOverlaySync';
import type { Instance, ProjectInterface, SelectedTask } from '@/types/interface';

const PROJECT_INTERFACE: Pick<ProjectInterface, 'task'> = {
  task: [
    { name: 'claim_mail', label: '领取邮件', entry: 'MaaPetit_ClaimMail' },
    { name: 'pond_loop', label: '人工渔场', entry: 'MaaPetit_Pond' },
    { name: 'fishing_spot', label: '定点自动钓鱼', entry: 'MaaPetit_Fishing' },
    { name: 'fishing_coastal', label: '海岸巡逻自动钓鱼', entry: 'MaaPetit_CoastalFishing' },
    { name: 'fishing_bazaar_bridge', label: '星空街市绕桥钓鱼', entry: 'MaaPetit_BazaarBridgeFishing' },
    { name: 'auto_cook', label: '自动做菜', entry: 'MaaPetit_AutoCook' },
    { name: 'close_game', label: '关闭游戏', entry: 'MaaPetit_CloseGame' },
  ],
};

function makeTask(
  id: string,
  taskName: string,
  enabled = true,
  customName?: string,
): SelectedTask {
  return {
    id,
    taskName,
    enabled,
    expanded: false,
    optionValues: {},
    customName,
  };
}

function makeInstance(
  id: string,
  isRunning: boolean,
  selectedTasks: SelectedTask[],
): Pick<Instance, 'id' | 'isRunning' | 'selectedTasks'> {
  return { id, isRunning, selectedTasks };
}

describe('fishing overlay visibility & active detection', () => {
  it('recognizes pond patrol by entry without a custom name', () => {
    expect(isFishingOverlayActive({
      quickFishingStatus: 'idle',
      instances: [makeInstance('pond', true, [makeTask('task', 'pond_loop')])],
      projectInterface: PROJECT_INTERFACE,
    })).toBe(true);
  });

  it('stays inactive when no fishing task is running', () => {
    const active = isFishingOverlayActive({
      quickFishingStatus: 'idle',
      instances: [
        makeInstance('inst-1', false, [makeTask('t1', 'fishing_coastal', true)]),
        makeInstance('inst-2', true, [makeTask('t2', 'auto_cook', true)]),
      ],
      instanceTaskRunStatus: {
        'inst-2': { t2: 'running' },
      },
      projectInterface: PROJECT_INTERFACE,
    });

    expect(active).toBe(false);
    expect(shouldShowFishingOverlay(true, 'fishing', active)).toBe(false);
    expect(shouldShowFishingOverlay(true, 'always', active)).toBe(true);
    expect(shouldShowFishingOverlay(false, 'always', true)).toBe(false);
  });

  it('tracks quick fishing status and deactivates once stopping or idle', () => {
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'starting',
        instances: [],
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'fishing',
        instances: [],
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'stopping',
        instances: [],
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);
  });

  it('activates only during the fishing step in a multi-task instance queue', () => {
    const instance = makeInstance('inst-queue', true, [
      makeTask('t-mail', 'claim_mail', true),
      makeTask('t-fish', 'fishing_coastal', true),
      makeTask('t-close', 'close_game', true),
    ]);

    // 刚点击开始尚未收到后端状态时，首任务是领邮件，不应提前弹出钓鱼悬浮窗
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {},
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 领邮件执行中
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'running', 't-fish': 'pending', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 领邮件刚结束，即将进入钓鱼任务
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'pending', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 钓鱼任务执行中
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'running', 't-close': 'pending' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 钓鱼已结束，进入关闭游戏阶段时立即退出挂机态
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'succeeded', 't-close': 'running' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);

    // 全部任务终态但 isRunning 尚未回落的一帧也应返回 false
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [instance],
        instanceTaskRunStatus: {
          'inst-queue': { 't-mail': 'succeeded', 't-fish': 'succeeded', 't-close': 'succeeded' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(false);
  });

  it('activates immediately when a standalone fishing preset starts and supports single-task runs', () => {
    const fishingPreset = makeInstance('inst-fish', true, [
      makeTask('t-fish', 'fishing_bazaar_bridge', true),
      makeTask('t-close', 'close_game', false),
    ]);

    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [fishingPreset],
        instanceTaskRunStatus: {},
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);

    // 未勾选但被单任务触发运行的钓鱼任务同样生效
    const singleRunInstance = makeInstance('inst-single', true, [
      makeTask('t-fish', 'custom_task', false, '自定义钓鱼'),
    ]);
    expect(
      isFishingOverlayActive({
        quickFishingStatus: 'idle',
        instances: [singleRunInstance],
        instanceTaskRunStatus: {
          'inst-single': { 't-fish': 'running' },
        },
        projectInterface: PROJECT_INTERFACE,
      }),
    ).toBe(true);
  });
});
