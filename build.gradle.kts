plugins {
    kotlin("jvm") version "2.0.21"
    `java-library`
    `maven-publish`
    signing
    id("org.jreleaser") version "1.15.0"
}

group = "io.github.yeliulee"
version = "1.0.1"

repositories {
    mavenCentral()
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime:1.23.2")
    implementation("org.openpnp:opencv:4.9.0-0")
    testImplementation(kotlin("test"))
}

// Configure JAR manifest
tasks.jar {
    manifest {
        attributes(
            "Implementation-Title" to project.name,
            "Implementation-Version" to project.version,
            "Implementation-Vendor" to "io.github.yeliulee"
        )
    }
}

tasks.test {
    useJUnitPlatform()
}

// Configure Maven publishing
java {
    withJavadocJar()
    withSourcesJar()
}

publishing {
    publications {
        create<MavenPublication>("maven") {
            groupId = project.group.toString()
            artifactId = project.name
            version = project.version.toString()
            
            from(components["java"])
            
            pom {
                name.set("Rembg")
                description.set("Background removal library for JVM - Kotlin port of rembg")
                url.set("https://github.com/yeliulee/rembg-kt")
                inceptionYear.set("2025")
                
                licenses {
                    license {
                        name.set("MIT License")
                        url.set("https://opensource.org/licenses/MIT")
                    }
                }
                
                developers {
                    developer {
                        id.set("yeliulee")
                        name.set("Sherman Chu")
                        email.set("yeliuleet@gmail.com")
                    }
                }
                
                scm {
                    connection.set("scm:git:git://github.com/yeliulee/rembg-kt.git")
                    developerConnection.set("scm:git:ssh://git@github.com/yeliulee/rembg-kt.git")
                    url.set("https://github.com/yeliulee/rembg-kt")
                }
            }
        }
    }
    
    repositories {
        maven {
            url = layout.buildDirectory.dir("staging-deploy").get().asFile.toURI()
        }
    }
}

// Configure signing
signing {
    // Only sign if GPG keys are configured
    setRequired({
        gradle.taskGraph.hasTask("publish") || gradle.taskGraph.hasTask("jreleaserDeploy")
    })
    sign(publishing.publications["maven"])
}

// Configure JReleaser
jreleaser {
    project {
        name.set("rembg")
        description.set("Background removal library for JVM - Kotlin port of rembg from Python")
        authors.set(listOf("Sherman Chu"))
        license.set("MIT")
        links {
            homepage.set("https://github.com/yeliulee/rembg-kt")
        }
        inceptionYear.set("2025")
    }
    
    signing {
        active.set(org.jreleaser.model.Active.ALWAYS)
        armored.set(true)
    }
    
    deploy {
        maven {
            mavenCentral {
                create("sonatype") {
                    active.set(org.jreleaser.model.Active.ALWAYS)
                    url.set("https://central.sonatype.com/api/v1/publisher")
                    stagingRepository(layout.buildDirectory.dir("staging-deploy").get().asFile.path)
                }
            }
        }
    }
}

// Task for running Main.kt
tasks.register<JavaExec>("runMain") {
    group = "application"
    description = "Run the main application"
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set("io.github.yeliulee.rembg.MainKt")
}

kotlin {
    jvmToolchain(17)
}