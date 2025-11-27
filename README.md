# Rembg-KT

[![Maven Central](https://img.shields.io/maven-central/v/io.github.yeliulee/rembg.svg?label=Maven%20Central)](https://central.sonatype.com/artifact/io.github.yeliulee/rembg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

English | [简体中文](README_zh.md)

A Kotlin/JVM port of [rembg](https://github.com/danielgatis/rembg), a tool to remove images background using deep learning models.

## Features

- 🚀 Pure Kotlin/JVM implementation
- 🎯 Multiple pre-trained models support (BiRefNet, U2Net, DIS, etc.)
- 🔧 Custom model loading (local files, bytes, streams)
- 🖼️ Easy-to-use API
- 💻 CPU inference (GPU support not yet implemented)

## Installation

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

## Quick Start

### Basic Usage

```kotlin
import io.github.yeliulee.rembg.Rembg
import java.io.File
import javax.imageio.ImageIO

fun main() {
    // Remove background from file (using default u2net model)
    val output = Rembg.remove("input.jpg")
    ImageIO.write(output, "png", File("output.png"))
    
    // Or use BufferedImage
    val inputImage = ImageIO.read(File("input.jpg"))
    val outputImage = Rembg.remove(inputImage)
    ImageIO.write(outputImage, "png", File("output.png"))
}
```

### Using Specific Models

```kotlin
import io.github.yeliulee.rembg.Rembg
import io.github.yeliulee.rembg.SessionFactory

// Use BiRefNet General model (best quality)
val session1 = SessionFactory.createSession("birefnet-general")
val output1 = Rembg.remove("input.jpg", session1)

// Use U2Net model (default)
val session2 = SessionFactory.createSession("u2net")
val output2 = Rembg.remove("input.jpg", session2)

// Use portrait-specific model
val session3 = SessionFactory.createSession("birefnet-portrait")
val output3 = Rembg.remove("input.jpg", session3)
```

### Advanced Options

```kotlin
import java.awt.Color

// Get only the mask (black/white)
val mask = Rembg.remove(
    input = "input.jpg",
    onlyMask = true
)

// Apply post-processing to mask
val processed = Rembg.remove(
    input = "input.jpg",
    postProcessMask = true
)

// Add background color instead of transparent
val withBg = Rembg.remove(
    input = "input.jpg",
    backgroundColor = Color.WHITE
)
```

### Using Custom Models

```kotlin
import io.github.yeliulee.rembg.ModelSource
import io.github.yeliulee.rembg.SessionFactory
import java.io.File
import java.nio.file.Paths

// Load custom model from local file
val customSession = SessionFactory.createSession(
    modelName = "u2net",
    modelSource = ModelSource.fromPath(Paths.get("path/to/custom-model.onnx"))
)
val output = Rembg.remove("input.jpg", customSession)

// Load from bytes
val modelBytes = File("model.onnx").readBytes()
val session2 = SessionFactory.createSession(
    modelName = "u2net",
    modelSource = ModelSource.fromBytes(modelBytes)
)

// Load from input stream
File("model.onnx").inputStream().use { stream ->
    val session3 = SessionFactory.createSession(
        modelName = "u2net",
        modelSource = ModelSource.fromStream(stream)
    )
}
```

### Java Compatibility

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
        // Simple usage
        BufferedImage output = Rembg.remove("input.jpg", null, false, false, null);
        ImageIO.write(output, "png", new File("output.png"));
        
        // With specific model
        BaseSession session = SessionFactory.createSession("birefnet-general", null, null);
        BufferedImage output2 = Rembg.remove("input.jpg", session, false, false, null);
        
        // With background color
        BufferedImage output3 = Rembg.remove("input.jpg", null, false, false, Color.WHITE);
        ImageIO.write(output3, "png", new File("output-white-bg.png"));
    }
}
```

## Available Models

By default (when using `ModelSource.AutoDownload` or not specifying a `modelSource`), models are automatically downloaded and cached in the `.u2net` directory:

- **Default location**: `~/.u2net/` (user home directory)
- **Custom location**: Set environment variable `U2NET_HOME` to specify a different directory
- **XDG Base Directory**: Respects `XDG_DATA_HOME` environment variable on Linux

You can also load custom models using `ModelSource` - see [Using Custom Models](#using-custom-models) section.

Use `SessionFactory.createSession(modelName)` to create a session with one of these models:

### BiRefNet Models (Recommended)

- **birefnet-general**: A pre-trained model for general use cases (best overall quality)
- **birefnet-general-lite**: A lightweight version of the general model
- **birefnet-portrait**: A pre-trained model for human portraits
- **birefnet-dis**: A pre-trained model for dichotomous image segmentation (DIS)
- **birefnet-hrsod**: A pre-trained model for high-resolution salient object detection (HRSOD)
- **birefnet-cod**: A pre-trained model for concealed object detection (COD)
- **birefnet-massive**: A pre-trained model trained with massive dataset

### U2Net Models

- **u2net**: A pre-trained model for general use cases (default)
- **u2netp**: A lightweight version of u2net model
- **u2net-human-seg**: A pre-trained model for human segmentation
- **u2net-cloth-seg**: A pre-trained model for cloth parsing (upper body, lower body, and full body)

### IS-Net/DIS Models

- **isnet-general-use**: A new pre-trained model for general use cases
- **isnet-anime**: A high-accuracy segmentation for anime characters

### Other Models

- **silueta**: Same as u2net but the size is reduced to 43MB
- **bria-rmbg**: A pre-trained model for general background removal

### Limitations

- **SAM models are not supported**: The SAM (Segment Anything Model) from the original Python version is not yet ported to this Kotlin implementation
- **CPU inference only**: GPU acceleration is not currently implemented. All inference runs on CPU using ONNX Runtime

## Requirements

- Java 17 or higher
- Kotlin 2.0 or higher (if using Kotlin)

## Credits

This project is a Kotlin/JVM port of the original [rembg](https://github.com/danielgatis/rembg) Python library by [Daniel Gatis](https://github.com/danielgatis).

Special thanks to:

- **[rembg](https://github.com/danielgatis/rembg)** - The original Python Project
- **ONNX Runtime** - For model inference
- **OpenCV** - For image processing

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

If you encounter any issues or have questions, please [open an issue](https://github.com/yeliulee/rembg-kt/issues).
