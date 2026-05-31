%% Скрипт trainUnetVisual.m
% Этот скрипт:
% 1. Загружает разделённые датасторы dsTrain и dsVal.
% 2. Создаёт кастомную архитектуру автоэнкодера для семантической сегментации.
% 3. Визуализирует граф архитектуры.
% 4. Настраивает гиперпараметры обучения и запускает обучение.
% 5. Сохраняет обученную модель.

%% 1. Загрузка разделенных датасторов
if ~exist('dsTrain','var') || ~exist('dsVal','var')
    load('splitDataset.mat','dsTrain','dsVal');
end

%% 2. Создание кастомной архитектуры автоэнкодера
inputSize = [256 256 3];   % Размер входного изображения
numClasses = 2;            % Два класса: сорняк и фон

% Определение слоев кастомного автоэнкодера
layers = [
    % Энкодер: сжатие входного изображения
    imageInputLayer(inputSize, 'Name', 'input')
    
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
    
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
    
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
    batchNormalizationLayer('Name', 'bn3')
    reluLayer('Name', 'relu3')
    
    % Декодер: восстановление маски сегментации
    transposedConv2dLayer(2, 32, 'Stride', 2, 'Cropping', 'same', 'Name', 'upconv1')
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv4')
    batchNormalizationLayer('Name', 'bn4')
    reluLayer('Name', 'relu4')
    
    transposedConv2dLayer(2, 16, 'Stride', 2, 'Cropping', 'same', 'Name', 'upconv2')
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv5')
    batchNormalizationLayer('Name', 'bn5')
    reluLayer('Name', 'relu5')
    
    % Выходной слой для сегментации
    convolution2dLayer(1, numClasses, 'Padding', 'same', 'Name', 'conv6')
    softmaxLayer('Name', 'softmax')           % Для многоклассовой классификации
    pixelClassificationLayer('Name', 'output') % Слой классификации пикселей
];

%% 3. Визуализация архитектуры
% Построим граф архитектуры для визуальной проверки
figure;
plot(layerGraph(layers));
title('Граф кастомной архитектуры автоэнкодера');

%% 4. Настройка гиперпараметров обучения
options = trainingOptions('adam', ...                    % Оптимизатор Adam
    'MaxEpochs', 50, ...                                  % Количество эпох
    'InitialLearnRate', 1e-3, ...                         % Начальная скорость обучения
    'MiniBatchSize', 8, ...                               % Размер мини-батча (подходящий для NVIDIA RTX 3070)
    'Shuffle', 'every-epoch', ...                         % Перемешивание данных после каждой эпохи
    'ValidationData', dsVal, ...                          % Валидационный датастор
    'ValidationFrequency', 20, ...                        % Частота валидации (каждые 20 итераций)
    'Verbose', true, ...                                  % Подробный вывод в командном окне
    'Plots', 'training-progress', ...                     % Отображение графика обучения
    'ExecutionEnvironment', 'auto');                    % Автоматический выбор среды выполнения (GPU, если доступно)

%% 5. Запуск обучения
[net, info] = trainNetwork(dsTrain, layers, options);

%% 6. Сохранение обученной модели
save('trainedAutoencoder4.mat', 'net', 'info');

fprintf('Обучение завершено. Модель сохранена в файле "trainedAutoencoder.mat".\n');