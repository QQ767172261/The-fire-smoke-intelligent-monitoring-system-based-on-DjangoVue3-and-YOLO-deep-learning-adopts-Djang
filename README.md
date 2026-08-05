智慧火灾检测-**火灾烟雾智能检测系统** 基于Django+Vue3与YOLO深度学习的火灾烟雾智能监测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e59ccf4818f04252a081f94f833f5fe6.png)
，基于YOLO深度学习模型，支持图片、批量图片、视频、摄像头实时检测，可识别火焰与烟雾并进行提示。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5a37375c302c49d593bbb7af4d4a943b.png)

采用Django+Vue3前后端分离架构，含用户端与管理端界面，具备监控区域管理、火情记录归档、任务管理、智能问答、数据大屏、记录导出等功能。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d691f9e237f64b99ad1736b6c56845e3.png)

内含MySQL数据库文件、启动脚本、部署教程、初始化SQL文件
在这里插入图片描述
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/90f4c35ca6274f609710f167983ecbba.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f78bc777d2114babb94c2efdb6e908d1.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/95e2669fdb244fb383d77effbc6910b0.png)
这是一套非常完整且具备工业级应用潜力的**火灾烟雾智能检测系统**。根据你提供的截图（包括注册、登录、火情检测中心、数据大屏、个人中心、管理员后台），该系统不仅包含了核心的 AI 识别功能，还具备完善的业务流转逻辑。

由于这是一个全栈工程，代码量较大，我将为你提供**核心架构设计**、**数据库模型**、**YOLO 推理逻辑**以及**前后端关键代码**，帮助你快速复现这套系统。

---

### 1. 系统架构设计

- **前端**：Vue 3 + Vite + Element Plus + ECharts（用于数据大屏）。
- **后端**：Django + Django REST Framework (DRF)。
- **AI 核心**：Ultralytics YOLOv8（针对火焰和烟雾进行训练）。
- **数据库**：MySQL。

---

### 2. 数据库模型设计 (Django)

根据截图中的“检测记录”、“监控区域”、“用户管理”，我们需要设计以下核心模型。

**文件路径：`backend/detect_system/models.py`**

```python
from django.db import models
from django.contrib.auth.models import AbstractUser

# 1. 用户表 (扩展自带用户)
class User(AbstractUser):
    phone = models.CharField(max_length=11, blank=True, null=True, verbose_name="手机号")
    avatar = models.ImageField(upload_to='avatars/', default='avatars/default.png', verbose_name="头像")
    role = models.CharField(max_length=10, choices=[('admin', '管理员'), 'user', '普通用户')], default='user')

# 2. 监控区域表
class MonitorArea(models.Model):
    name = models.CharField(max_length=100, verbose_name="区域名称")
    location = models.CharField(max_length=200, verbose_name="地理位置描述")
    description = models.TextField(blank=True, verbose_name="备注")

    def __str__(self):
        return self.name

# 3. 检测记录表
class DetectionRecord(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, verbose_name="检测用户")
    area = models.ForeignKey(MonitorArea, on_delete=models.SET_NULL, null=True, verbose_name="监控区域")
    image = models.ImageField(upload_to='detection_images/', verbose_name="检测图片")
    result_image = models.ImageField(upload_to='result_images/', verbose_name="结果图片")
    fire_count = models.IntegerField(default=0, verbose_name="火焰数量")
    smoke_count = models.IntegerField(default=0, verbose_name="烟雾数量")
    confidence = models.FloatField(verbose_name="最高置信度")
    risk_level = models.CharField(max_length=10, choices=[('low', '低风险'), ('medium', '中风险'), ('high', '高风险')], default='low')
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="检测时间")

    def __str__(self):
        return f"{self.user.username} - {self.created_at}"
```

---

### 3. AI 核心推理代码 (YOLOv8)

这是系统的“大脑”。你需要加载训练好的 `best.pt` 模型（针对火焰和烟雾训练）。

**文件路径：`backend/utils/yolo_detector.py`**

```python
from ultralytics import YOLO
import cv2
import numpy as np
import os

# 加载模型 (确保 best.pt 在同级目录或指定路径)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'weights', 'best.pt')
model = YOLO(MODEL_PATH)

class FireSmokeDetector:
    def __init__(self):
        self.classes = {0: 'Fire', 1: 'Smoke'} # 假设 0是火焰，1是烟雾

    def detect_image(self, image_path, conf_threshold=0.25):
        """
        单张图片检测
        """
        # 读取图片
        img = cv2.imread(image_path)
        if img is None:
            return None, "图片读取失败"

        # YOLO 推理
        results = model(img, conf=conf_threshold)
        result = results[0]
        
        fire_count = 0
        smoke_count = 0
        max_conf = 0.0

        # 解析结果并绘图
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            
            if conf > max_conf:
                max_conf = conf

            label = self.classes[cls]
            color = (0, 0, 255) if cls == 0 else (0, 165, 255) # 火焰红，烟雾橙
            
            # 计数
            if cls == 0: fire_count += 1
            else: smoke_count += 1

            # 绘制矩形框和标签
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f'{label} {conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 判断风险等级
        risk = "low"
        if fire_count > 0 or smoke_count > 3:
            risk = "high"
        elif smoke_count > 0:
            risk = "medium"

        return {
            "image": img, # OpenCV 格式图像
            "fire_count": fire_count,
            "smoke_count": smoke_count,
            "risk_level": risk,
            "max_conf": max_conf
        }, "success"
```

---

### 4. 后端接口实现 (Django REST Framework)

处理图片上传、调用 AI、保存记录。

**文件路径：`backend/detect_system/views.py`**

```python
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from .models import DetectionRecord, MonitorArea
from utils.yolo_detector import FireSmokeDetector
import cv2
import os
from django.conf import settings
import uuid

detector = FireSmokeDetector()

@api_view(['POST'])
@permission_classes([IsAuthenticated])
def detect_fire_smoke(request):
    """
    上传并检测火灾烟雾
    """
    image_file = request.FILES.get('image')
    area_id = request.data.get('area_id')
    conf_threshold = float(request.data.get('conf_threshold', 0.25))

    if not image_file:
        return Response({"error": "未上传文件"}, status=400)

    # 1. 保存原始图片
    unique_filename = f"{uuid.uuid4()}.jpg"
    original_path = os.path.join(settings.MEDIA_ROOT, 'uploads', unique_filename)
    os.makedirs(os.path.dirname(original_path), exist_ok=True)
    
    with open(original_path, 'wb+') as destination:
        for chunk in image_file.chunks():
            destination.write(chunk)

    # 2. 调用 YOLO 模型检测
    result_data, msg = detector.detect_image(original_path, conf_threshold)
    
    if msg != "success":
        return Response({"error": msg}, status=500)

    # 3. 保存结果图片
    result_img_path = os.path.join(settings.MEDIA_ROOT, 'results', f"result_{unique_filename}")
    os.makedirs(os.path.dirname(result_img_path), exist_ok=True)
    cv2.imwrite(result_img_path, result_data['image'])

    # 4. 存入数据库
    area = MonitorArea.objects.get(id=area_id) if area_id else None
    record = DetectionRecord.objects.create(
        user=request.user,
        area=area,
        image=f'uploads/{unique_filename}',
        result_image=f'results/result_{unique_filename}',
        fire_count=result_data['fire_count'],
        smoke_count=result_data['smoke_count'],
        confidence=result_data['max_conf'],
        risk_level=result_data['risk_level']
    )

    # 5. 返回结果
    return Response({
        "record_id": record.id,
        "fire_count": result_data['fire_count'],
        "smoke_count": result_data['smoke_count'],
        "risk_level": result_data['risk_level'],
        "result_image_url": request.build_absolute_uri(settings.MEDIA_URL + f'results/result_{unique_filename}')
    })
```

---

### 5. 前端核心代码 (Vue 3 + ECharts)

#### 检测页面 (上传图片与展示结果)

**文件路径：`frontend/src/views/Detection.vue`**

```html
<template>
  <div class="detection-container">
    <div class="left-panel">
      <el-upload
        class="upload-demo"
        drag
        action="#"
        :auto-upload="false"
        :on-change="handleFileChange"
      >
        <el-icon class="el-icon--upload"><upload-filled /></el-icon>
        <div class="el-upload__text">点击或拖拽上传图片</div>
      </el-upload>
      <el-button type="primary" @click="submitUpload" style="width:100%; margin-top: 20px;">开始检测</el-button>
    </div>

    <div class="right-panel">
      <div v-if="resultImage" class="result-box">
        <h3>检测结果</h3>
        <img :src="resultImage" alt="检测结果" />
        <div class="stats">
          <span>火焰: {{ fireCount }}</span>
          <span>烟雾: {{ smokeCount }}</span>
          <span :class="riskLevel === 'high' ? 'text-red' : 'text-green'">风险: {{ riskLevel }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import axios from 'axios'

const selectedFile = ref(null)
const resultImage = ref('')
const fireCount = ref(0)
const smokeCount = ref(0)
const riskLevel = ref('')

const handleFileChange = (file) => {
  selectedFile = file.raw
}

const submitUpload = async () => {
  if (!selectedFile) return
  
  const formData = new FormData()
  formData.append('image', selectedFile)
  formData.append('area_id', 1) // 示例区域ID

  try {
    const res = await axios.post('/api/detect/', formData, {
      headers: { 'Content-Type': 'multipart/form-data' }
    })
    
    resultImage.value = res.data.result_image_url
    fireCount.value = res.data.fire_count
    smokeCount.value = res.data.smoke_count
    riskLevel.value = res.data.risk_level
  } catch (error) {
    console.error("检测失败", error)
  }
}
</script>

<style scoped>
.detection-container { display: flex; gap: 20px; padding: 20px; background: #1f1f2e; height: 100vh; }
.left-panel, .right-panel { flex: 1; background: #2b2b3b; padding: 20px; border-radius: 8px; }
img { max-width: 100%; border-radius: 4px; }
.text-red { color: #ff4d4f; }
.text-green { color: #52c41a; }
</style>
```

#### 数据大屏 (ECharts 可视化)

**文件路径：`frontend/src/views/Dashboard.vue`**

```html
<template>
  <div class="dashboard">
    <div class="chart-item">
      <h3>近7天检测趋势</h3>
      <div ref="lineChart" style="width: 100%; height: 300px;"></div>
    </div>
    <div class="chart-item">
      <h3>火焰/烟雾占比</h3>
      <div ref="pieChart" style="width: 100%; height: 300px;"></div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import * as echarts from 'echarts'
import axios from 'axios'

const lineChart = ref(null)
const pieChart = ref(null)

onMounted(async () => {
  // 获取数据
  const { data } = await axios.get('/api/stats/dashboard/')
  
  // 初始化折线图
  const lineInstance = echarts.init(lineChart.value)
  lineInstance.setOption({
    xAxis: { type: 'category', data: data.dates },
    yAxis: { type: 'value' },
    series: [{ data: data.counts, type: 'line', smooth: true, itemStyle: { color: '#5470C6' } }]
  })

  // 初始化饼图
  const pieInstance = echarts.init(pieChart.value)
  pieInstance.setOption({
    series: [{
      type: 'pie',
      data: [
        { value: data.fire_total, name: '火焰' },
        { value: data.smoke_total, name: '烟雾' }
      ],
      color: ['#FF4D4F', '#FAAD14']
    }]
  })
})
</script>
```

### 6. 部署与运行

1. **启动后端**：
   - 配置 `settings.py` 中的数据库连接。
   - 运行 `python manage.py makemigrations` 和 `migrate`。
   - 运行 `python manage.py runserver`。

2. **启动前端**：
   - 进入 `frontend` 目录。
   - 运行 `npm install`。
   - 运行 `npm run dev`。

3. **管理员账号**：
   - 运行 `python manage.py createsuperuser` 创建管理员，登录 `/admin` 查看后台数据。

这套代码框架涵盖了从**AI 推理**到**前端展示**的完整流程，你可以直接基于此进行二次开发，例如添加视频流检测（使用 OpenCV 读取 RTSP 流）或更复杂的 RAG 问答功能。
