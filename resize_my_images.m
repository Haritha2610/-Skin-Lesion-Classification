clear all;close all;clc;
srcFiles = dir('Y:\OTHER WORKS\2024 - 2025\BUSINESS PROJECTS\OCTOMBER - 2024\TK163829 - Pipelined Structure in the Classification of Skin Lesions Based on Alexnet CNN and SVM Model With Bi-Sectional Texture Features\BASE\CODE 1\DATASET\Melanoma\*.JPG');  % the folder in which ur images exists
for i = 1 : length(srcFiles)
filename = strcat('Y:\OTHER WORKS\2024 - 2025\BUSINESS PROJECTS\OCTOMBER - 2024\TK163829 - Pipelined Structure in the Classification of Skin Lesions Based on Alexnet CNN and SVM Model With Bi-Sectional Texture Features\BASE\CODE 1\DATASET\Melanoma\',srcFiles(i).name');
img = imread(filename);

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

newfilename=fullfile('Y:\OTHER WORKS\2024 - 2025\BUSINESS PROJECTS\OCTOMBER - 2024\TK163829 - Pipelined Structure in the Classification of Skin Lesions Based on Alexnet CNN and SVM Model With Bi-Sectional Texture Features\BASE\CODE 1\Resized_Images\Melanoma\',srcFiles(i).name');
imwrite(img_median,newfilename,'png');
end

close all