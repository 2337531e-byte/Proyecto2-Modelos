# Aplicación de Redes Bayesianas y Modelos Ocultos de Markov

Aplicación de escritorio desarrollada en Python con PyQt6 que permite crear, configurar, visualizar y realizar cálculos probabilísticos mediante **Redes Bayesianas** y **Modelos Ocultos de Markov (HMM)**.

El proyecto cuenta con una interfaz gráfica que facilita la interacción con ambos modelos, sin necesidad de utilizar comandos para las operaciones habituales.

## Características principales

### 1. Redes Bayesianas

- Creación y edición de nodos.
- Definición de estados y dependencias entre variables.
- Conexión de nodos mediante relaciones dirigidas.
- Configuración de tablas de probabilidad condicional (CPT).
- Validación de probabilidades y estructuras de la red.
- Detección y prevención de ciclos.
- Inferencia probabilística mediante el algoritmo de **Eliminación de Variables (Variable Elimination)**.
- Carga de redes de ejemplo.
- Guardado y carga de redes en formato JSON.
- Límite de 3 a 10 nodos.

### 2. Modelos Ocultos de Markov (HMM)

- Configuración de estados ocultos.
- Definición de símbolos u observaciones.
- Configuración de probabilidades iniciales.
- Edición de matrices de transición y emisión.
- Validación de vectores y matrices de probabilidad.
- Implementación de los siguientes algoritmos:
  - **Forward-Backward:** calcula probabilidades y distribuciones posteriores de los estados ocultos.
  - **Viterbi:** encuentra la secuencia de estados ocultos más probable.
  - **Baum-Welch:** estima los parámetros del modelo mediante un procedimiento iterativo.
- Guardado y carga de modelos en formato JSON.

### 3. Interfaz gráfica

- Menú principal para seleccionar el módulo de trabajo.
- Navegación entre Redes Bayesianas y HMM.
- Conservación del estado de los módulos al regresar al menú.
- Mensajes de validación y resultados dentro de la aplicación.

## Tecnologías utilizadas

- **Python 3:** lenguaje de programación.
- **PyQt6:** desarrollo de la interfaz gráfica.
- **JSON:** almacenamiento y recuperación de modelos.

## Requisitos

- Python 3.
- PyQt6.

## Instalación

1. Clonar el repositorio:

   git clone https://github.com/2337531e-byte/Proyecto2-Modelos.git

2. Entrar en la carpeta del proyecto:

   cd REPOSITORIO

3. Instalar la dependencia:

   pip install PyQt6

## Ejecución

Ejecutar el archivo principal:

python App_redes_bayesianas_HMM_guardar_cargar_corregido.py

Al iniciar, aparecerá el menú principal desde el cual se podrá acceder a cualquiera de los dos módulos.

## Almacenamiento de información

La aplicación utiliza archivos JSON para guardar y recuperar configuraciones.

- Las Redes Bayesianas almacenan sus nodos, estados, dependencias y tablas de probabilidad.
- Los modelos HMM almacenan sus estados, símbolos, secuencias, probabilidades iniciales y matrices de transición y emisión.

Esto permite conservar los modelos y continuar trabajando con ellos posteriormente.

## Documentación

Para conocer detalladamente el funcionamiento de la aplicación, consulta el siguiente documento:

- [Manual de Usuario](MANUAL_DE_USUARIO.md)

## Integrantes

- [Julio Andres Rivera Molinero](https://github.com/2337531e-byte)
- [Christopher Adrian Villaseñor Espino](https://github.com/chrisidfc)
- [Emiliano Valdes Aguirre](https://github.com/yh9dwygzzd-oss)

## Objetivo académico

Este proyecto tiene como finalidad aplicar conceptos de inteligencia artificial y probabilidad mediante la implementación de modelos probabilísticos.

Se busca facilitar la comprensión y experimentación con Redes Bayesianas y Modelos Ocultos de Markov a través de una herramienta gráfica e interactiva.
