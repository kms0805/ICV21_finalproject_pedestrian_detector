function record = info_from_anno(filename)
% INFO_FROM_ANNO Parse INRIA annotation file to extract image name and bounding boxes.

fid = fopen(filename, 'rt');
record.imgname = [];
record.objects.bbox = [];

name_prefix = 'Image filename';
bbox_prefix = 'Bounding';

while true
    line = fgetl(fid);
    if ~ischar(line), break; end

    if strncmp(line, name_prefix, numel(name_prefix))
        tokens = regexp(line, '"(.+)"', 'tokens');
        if ~isempty(tokens)
            record.imgname = tokens{1}{1};
        end
    elseif strncmp(line, bbox_prefix, numel(bbox_prefix))
        nums = regexp(line, '(\d+)\D+(\d+)\D+(\d+)\D+(\d+)\D+(\d+)', 'tokens');
        if ~isempty(nums)
            vals = str2double(nums{1});
            obj_idx = vals(1);
            record.objects(obj_idx).bbox = vals(2:5);
        end
    end
end

fclose(fid);
end
