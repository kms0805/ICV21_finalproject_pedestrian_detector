function [w, b] = train_svm(pos_features, neg_features, npos, nneg)
% TRAIN_SVM Train a linear SVM classifier for pedestrian detection.
%   [w, b] = train_svm(pos_features, neg_features, npos, nneg)

X = [pos_features; neg_features];
y = zeros(npos + nneg, 1);
y(1:npos) = 1;

svm_model = fitcsvm(X, y, 'BoxConstraint', 1);
w = svm_model.Beta;
b = svm_model.Bias;
end
