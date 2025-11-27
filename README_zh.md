# Rembg-KT

[![Maven Central](https://img.shields.io/maven-central/v/io.github.yeliulee/rembg.svg?label=Maven%20Central)](https://central.sonatype.com/artifact/io.github.yeliulee/rembg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[English](README.md) | 简体中文

[rembg](https://github.com/danielgatis/rembg) 的 Kotlin/JVM 移植版本，一个使用深度学习模型移除图片背景的工具。

## 特性

- 🚀 纯 Kotlin/JVM 实现
- 🎯 支持多种预训练模型（BiRefNet、U2Net、DIS 等）
- 🔧 自定义模型加载（本地文件、字节数组、流）
- 🖼️ 简单易用的 API
- 💻 CPU 推理（暂未实现 GPU 支持）

## 安装

### Gradle (Kotlin DSL)

```kotlin
dependencies {
    implementation("io.github.yeliulee:rembg:1.0.1")
}
```

### Gradle (Groovy)

```groovy
dependencies {
    implementation 'io.github.yeliulee:rembg:1.0.1'
}
```

### Maven

```xml
<dependency>
    <groupId>io.github.yeliulee</groupId>
    <artifactId>rembg</artifactId>
    <version>1.0.1</version>
</dependency>
```

## 快速开始

### 基础用法

```kotlin
import io.github.yeliulee.rembg.Rembg
import java.io.File
import javax.imageio.ImageIO

fun main() {
    // 从文件移除背景（使用默认的 u2net 模型）
    val output = Rembg.remove("input.jpg")
    ImageIO.write(output, "png", File("output.png"))
    
    // 或使用 BufferedImage
    val inputImage = ImageIO.read(File("input.jpg"))
    val outputImage = Rembg.remove(inputImage)
    ImageIO.write(outputImage, "png", File("output.png"))
}
```

### 使用特定模型

```kotlin
import io.github.yeliulee.rembg.Rembg
import io.github.yeliulee.rembg.SessionFactory

// 使用 BiRefNet General 模型（最佳质量）
val session1 = SessionFactory.createSession("birefnet-general")
val output1 = Rembg.remove("input.jpg", session1)

// 使用 U2Net 模型（默认）
val session2 = SessionFactory.createSession("u2net")
val output2 = Rembg.remove("input.jpg", session2)

// 使用人像专用模型
val session3 = SessionFactory.createSession("birefnet-portrait")
val output3 = Rembg.remove("input.jpg", session3)
```

### 高级选项

```kotlin
import java.awt.Color

// 仅获取蒙版（黑白）
val mask = Rembg.remove(
    input = "input.jpg",
    onlyMask = true
)

// 对蒙版应用后处理
val processed = Rembg.remove(
    input = "input.jpg",
    postProcessMask = true
)

// 添加背景色而非透明背景
val withBg = Rembg.remove(
    input = "input.jpg",
    backgroundColor = Color.WHITE
)
```

### 使用自定义模型

```kotlin
import io.github.yeliulee.rembg.ModelSource
import io.github.yeliulee.rembg.SessionFactory
import java.io.File
import java.nio.file.Paths

// 从本地文件加载自定义模型
val customSession = SessionFactory.createSession(
    modelName = "u2net",
    modelSource = ModelSource.fromPath(Paths.get("path/to/custom-model.onnx"))
)
val output = Rembg.remove("input.jpg", customSession)

// 从字节数组加载
val modelBytes = File("model.onnx").readBytes()
val session2 = SessionFactory.createSession(
    modelName = "u2net",
    modelSource = ModelSource.fromBytes(modelBytes)
)

// 从输入流加载
File("model.onnx").inputStream().use { stream ->
    val session3 = SessionFactory.createSession(
        modelName = "u2net",
        modelSource = ModelSource.fromStream(stream)
    )
}
```

### Java 兼容性

```java
import io.github.yeliulee.rembg.Rembg;
import io.github.yeliulee.rembg.SessionFactory;
import io.github.yeliulee.rembg.sessions.BaseSession;
import javax.imageio.ImageIO;
import java.io.File;
import java.awt.Color;
import java.awt.image.BufferedImage;

public class Example {
    public static void main(String[] args) throws Exception {
        // 简单用法
        BufferedImage output = Rembg.remove("input.jpg", null, false, false, null);
        ImageIO.write(output, "png", new File("output.png"));
        
        // 使用特定模型
        BaseSession session = SessionFactory.createSession("birefnet-general", null, null);
        BufferedImage output2 = Rembg.remove("input.jpg", session, false, false, null);
        
        // 添加背景色
        BufferedImage output3 = Rembg.remove("input.jpg", null, false, false, Color.WHITE);
        ImageIO.write(output3, "png", new File("output-white-bg.png"));
    }
}
```

## 可用模型

默认情况下（使用 `ModelSource.AutoDownload` 或不指定 `modelSource`），模型会自动下载并缓存到 `.u2net` 目录：

- **默认位置**：`~/.u2net/`（用户主目录）
- **自定义位置**：设置环境变量 `U2NET_HOME` 指定不同的目录
- **XDG 基础目录**：在 Linux 上遵循 `XDG_DATA_HOME` 环境变量

你也可以使用 `ModelSource` 加载自定义模型 - 参见[使用自定义模型](#使用自定义模型)章节。

使用 `SessionFactory.createSession(modelName)` 创建以下模型之一的会话：

### BiRefNet 模型（推荐）

- **birefnet-general**：通用场景的预训练模型（最佳整体质量）
- **birefnet-general-lite**：通用模型的轻量版
- **birefnet-portrait**：人像专用预训练模型
- **birefnet-dis**：二分图像分割（DIS）预训练模型
- **birefnet-hrsod**：高分辨率显著物体检测（HRSOD）预训练模型
- **birefnet-cod**：隐藏物体检测（COD）预训练模型
- **birefnet-massive**：使用大规模数据集训练的预训练模型

### U2Net 模型

- **u2net**：通用场景预训练模型（默认）
- **u2netp**：u2net 模型的轻量版
- **u2net-human-seg**：人体分割预训练模型
- **u2net-cloth-seg**：服装解析预训练模型（上身、下身和全身）

### IS-Net/DIS 模型

- **isnet-general-use**：通用场景的新预训练模型
- **isnet-anime**：动漫角色的高精度分割

### 其他模型

- **silueta**：与 u2net 相同，但体积缩小至 43MB
- **bria-rmbg**：通用背景移除预训练模型

### 限制

- **不支持 SAM 模型**：原始 Python 版本中的 SAM（Segment Anything Model）尚未移植到此 Kotlin 实现
- **仅支持 CPU 推理**：当前未实现 GPU 加速。所有推理都在 CPU 上使用 ONNX Runtime 运行

## 环境要求

- Java 17 或更高版本
- Kotlin 2.0 或更高版本（如果使用 Kotlin）

## 致谢

本项目是 [Daniel Gatis](https://github.com/danielgatis) 开发的原始 [rembg](https://github.com/danielgatis/rembg) Python 库的 Kotlin/JVM 移植版本。

特别感谢：

- **[rembg](https://github.com/danielgatis/rembg)** - 原始 Python 项目
- **ONNX Runtime** - 模型推理
- **OpenCV** - 图像处理

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

## 贡献

欢迎贡献！请随时提交 Pull Request。

## 支持

如果遇到任何问题或有疑问，请[提交 issue](https://github.com/yeliulee/rembg-kt/issues)。
