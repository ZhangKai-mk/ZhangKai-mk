import { createRouter, createWebHistory } from 'vue-router'
import AlarmDetailView from '../views/AlarmDetailView.vue'
import AlarmListView from '../views/AlarmListView.vue'
import AnnotationView from '../views/AnnotationView.vue'
import DeviceListView from '../views/DeviceListView.vue'
import MultiModelView from '../views/MultiModelView.vue'
import SnapshotView from '../views/SnapshotView.vue'
import VideoView from '../views/VideoView.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      name: 'alarms',
      component: AlarmListView,
    },
    {
      path: '/alarms/:id',
      name: 'alarm-detail',
      component: AlarmDetailView,
    },
    {
      path: '/devices',
      name: 'devices',
      component: DeviceListView,
    },
    {
      path: '/video',
      name: 'video',
      component: VideoView,
    },
    {
      path: '/multi-model',
      name: 'multi-model',
      component: MultiModelView,
    },
    {
      path: '/snapshots',
      name: 'snapshots',
      component: SnapshotView,
    },
    {
      path: '/annotations',
      name: 'annotations',
      component: AnnotationView,
    },
  ],
})

export default router
