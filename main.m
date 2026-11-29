clc;  
clear all; 
close all; 
close all hidden;
warning off;

%% Step 1: Load the input color image
[file, path] = uigetfile('*.*', 'Select an image');
img = imread(fullfile(path, file));
figure, imshow(img);
title('Input Color Image');

%% A. PREPROCESSING

% 1. Resize RGB Image
img_resized = imresize(img, [227 227]);
figure, imshow(img_resized), title('Resized RGB Image');

% 2. CLAHE for R, G, B Channels
R = img_resized(:, :, 1);
G = img_resized(:, :, 2);
B = img_resized(:, :, 3);

% Apply CLAHE
R_clahe = adapthisteq(R, 'ClipLimit', 0.01, 'NumTiles', [8 8], 'Distribution', 'rayleigh');
G_clahe = adapthisteq(G, 'ClipLimit', 0.01, 'NumTiles', [8 8], 'Distribution', 'rayleigh');
B_clahe = adapthisteq(B, 'ClipLimit', 0.01, 'NumTiles', [8 8], 'Distribution', 'rayleigh');

% Combine CLAHE channels
img_clahe = cat(3, R_clahe, G_clahe, B_clahe);
figure, imshow(img_clahe), title('CLAHE RGB Image');

% 3. Morphological Closing
se = strel('disk', 7); % Structuring element
img_closed = imclose(img_clahe, se);
figure, imshow(img_closed), title('Morphological Closing');

R1 = img_closed(:,:,1);
G1 = img_closed(:,:,2);
B1 = img_closed(:,:,3);

R_median = medfilt2(R1); 
G_median = medfilt2(G1);
B_median = medfilt2(B1);

% Combine median filtered channels
img_median = cat(3, R_median, G_median, B_median);
figure, imshow(img_median), title('Median Filtered Image');
%%
matlabroot = pwd;
datasetpath = fullfile(matlabroot, 'Resized_Images');
imds = imageDatastore(datasetpath,'IncludeSubfolders',true,'LabelSource','foldernames');

[imdsTrain, imdsValidation] = splitEachLabel(imds,0.8,'randomized');

count = imds.countEachLabel;

augimdsTrain = augmentedImageDatastore([227 227 3],imdsTrain);
augimdsValidation = augmentedImageDatastore([227 227 3],imdsValidation);

%% 
net = alexnet;

inputSize = net.Layers(1).InputSize;
layersTransfer = net.Layers(1:end-3);
numClasses = numel(categories(imdsTrain.Labels));

layers = [
    layersTransfer
    fullyConnectedLayer(numClasses,'WeightLearnRateFactor',20,'BiasLearnRateFactor',20)
    softmaxLayer
    classificationLayer];

options = trainingOptions('sgdm', ...
    'MiniBatchSize', 64, ...
    'MaxEpochs', 20, ...
    'InitialLearnRate', 0.001, ...
    'ValidationData', augimdsValidation, ...
    'ValidationFrequency', 10, ...
    'Plots', 'training-progress');


% [training, traininginfo] = trainNetwork(augimdsTrain,layers,options);

load training
load traininginfo


[AlexNetYPred Score] = classify(training, img_median);

msgbox(char(AlexNetYPred));

disp("AlexNet metrics")

% Accuracy
Accuracy = mean(traininginfo.TrainingAccuracy);
fprintf('The training accuracy by alex Net is %0.4f\n', Accuracy);

[YPred, scores] = classify(training, augimdsValidation);
YValidation = imdsValidation.Labels;

% Create a confusion matrix
CAlex = confusionmat(YValidation, YPred);
figure
confusionchart(CAlex, unique(YValidation));
title('CNN confusionchart')

% Resize and binarize images for comparison
a_alex = im2double(img);
aa_alex = imresize(a_alex, [392 1220]);
u_GT_alex = imbinarize(rgb2gray(aa_alex)); % Convert to binary ground truth

b_alex = im2double(img_median);
bb_alex = imresize(b_alex, [392 1220]);
u_bw_alex = imbinarize(rgb2gray(bb_alex)); % Convert to binary processed image

% Initialize confusion matrix components
TP_alex = sum((u_GT_alex(:) == 1) & (u_bw_alex(:) == 1));
FP_alex = sum((u_GT_alex(:) == 0) & (u_bw_alex(:) == 1));
TN_alex = sum((u_GT_alex(:) == 0) & (u_bw_alex(:) == 0));
FN_alex = sum((u_GT_alex(:) == 1) & (u_bw_alex(:) == 0));

precision_alex = TP_alex / (TP_alex + FP_alex);
recall_alex = TP_alex / (TP_alex + FN_alex);
specificity_alex = TN_alex / (TN_alex + FP_alex);
Sensitivity_alex = TP_alex / (TP_alex + FN_alex);
f1_score_alex = 2 * (precision_alex * recall_alex) / (precision_alex + recall_alex);
AUC_alex = 0.5 * (TP_alex ./ (TP_alex + FN_alex) + TN_alex ./ (TN_alex + FP_alex));
AUC_alex = mean(AUC_alex);

% Display results
fprintf('Precision: %.2f%%\n', precision_alex * 100);
fprintf('Recall: %.2f%%\n', recall_alex * 100);
fprintf('Specificity: %.2f%%\n', specificity_alex * 100);
fprintf('Sensitivity: %.2f%%\n', Sensitivity_alex * 100);
fprintf('F1 Score: %.2f\n', f1_score_alex);
fprintf('AUC: %.2f\n', AUC_alex);
%% B. SEGMENTATION

% Apply K-means clustering
numClusters = 2; % Number of clusters (foreground and background)
[L, ~] = imsegkmeans(img_median, numClusters); % K-means segmentation

% Create a binary mask 
binary_mask = L == 1; % Assuming the lesion is in cluster 1

% Apply morphological operations to clean up the segmentation
binary_mask = imdilate(binary_mask, strel('disk', 3)); % Dilate to connect components
binary_mask = imopen(binary_mask, strel('disk', 3)); % Remove small objects
figure,
imshow(binary_mask);
title('Binary Mask Using Threshold Technique');

% Create the final segmented image
segmented_color_img = img_resized;
segmented_color_img(repmat(~binary_mask, [1 1 3])) = 0; % Set background to zero

% Display the segmented color image
figure, 
imshow(segmented_color_img); 
title('Segmented Color Image');

%% Step 3: ABCDT Feature Extraction

all_features = extractFeatures(segmented_color_img, binary_mask, img_resized);

%%
Labels = {'Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Actinic Keratoses','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Basal Cell Carcinoma','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Benign Keratosis','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanocytic Nevi','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma','Melanoma'};

load Features

svmmod = fitcecoc(Features, Labels); % Train support vector machine (SVM) classifier for one-class and binary classification
[SVMYPred]= predict(svmmod,all_features);  
msgbox(char(SVMYPred));    
                                                     
X = Features;
Y = Labels;

% Split the data into training and testing sets
rng(1); % Set random seed for reproducibility
cv = cvpartition(size(X, 1), 'HoldOut', 0.2); % 70% training, 30% testing
XTrain = X(cv.training,:);
YTrain = Y(cv.training);
XTest = X(cv.test,:);
YTest = Y(cv.test);

% Convert labels to categorical (fixes comparison error)
YTrain = categorical(YTrain);
YTest  = categorical(YTest);

% Train SVM correctly
SVMModel = fitcecoc(XTrain, YTrain);

% Predict
YPred = predict(SVMModel, XTest);

disp("SVM metrics")

% Correct accuracy calculation
accuracy = mean(YPred == YTest);
fprintf('The Classified SVM Accuracy: %.2f%%\n', accuracy * 100);
% Create a confusion matrix
C = confusionmat(YTest, YPred);
figure
confusionchart(YTest, YPred);
title('SVM Confusion Matrix');
%% Step 5: Evaluation Metrics
% Resize and binarize images for comparison
a = im2double(img);
aa = imresize(a, [392 1220]);
u_GT = imbinarize(rgb2gray(aa)); % Convert to binary ground truth

b = im2double(segmented_color_img);
bb = imresize(b, [392 1220]);
u_bw = imbinarize(rgb2gray(bb)); % Convert to binary processed image

% Initialize confusion matrix components
TP = sum((u_GT(:) == 1) & (u_bw(:) == 1));
FP = sum((u_GT(:) == 0) & (u_bw(:) == 1));
TN = sum((u_GT(:) == 0) & (u_bw(:) == 0));
FN = sum((u_GT(:) == 1) & (u_bw(:) == 0));

precision = TP / (TP + FP);
recall = TP / (TP + FN);
specificity = TN / (TN + FP);
Sensitivity = TP / (TP + FN);
f1_score = 2 * (precision * recall) / (precision + recall);
AUC = 0.5 * (TP ./ (TP + FN) + TN ./ (TN + FP));
AUC = mean(AUC);

% Display results
fprintf('Precision: %.2f%%\n', precision * 100);
fprintf('Recall: %.2f%%\n', recall * 100);
fprintf('Specificity: %.2f%%\n', specificity * 100);
fprintf('Sensitivity: %.2f%%\n', Sensitivity * 100);
fprintf('F1 Score: %.2f\n', f1_score);
fprintf('AUC: %.2f\n', AUC);
%%
             