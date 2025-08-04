class_name HiddenLayer extends Resource

var neurons: Array = []
var numNeurons: int = 0
var layertype: String = "hidden"
var layerIndex: int = 0
var biasMatrix: Float32Matrix = Float32Matrix.new()
var neuronErrorTerms: Array = []

func _setup():
	neurons.clear()
	for i in range(numNeurons):
		var neuron = Neuron.new()
		neuron.neuronIndex = i
		

		neurons.append(neuron)
	biasMatrix = create_random_bias_matrix()
	






func _connect_to_previous_layer(previous_layer: HiddenLayer):

		for neuron in neurons:
			for prev_neuron in previous_layer.neurons:
				neuron.inputs.append(prev_neuron)
				prev_neuron.weights.append(randf_range(-1.0, 1.0)) 

				prev_neuron.outputs.append(neuron)





func calculate_outputs(next_layer: HiddenLayer) -> Float32Matrix:
	var input_matrix: Float32Matrix = create_input_matrix(next_layer)
	var weight_matrix: Float32Matrix = create_weight_matrix(next_layer)

	var output_matrix: Float32Matrix = input_matrix.mul(weight_matrix)
	for i in range(output_matrix.data.size()):
		output_matrix.data[i] += next_layer.biasMatrix.data[i]
		if is_nan(output_matrix.data[i]) or is_inf(output_matrix.data[i]):
			output_matrix.data[i] = 0.0
	

	for i in range(output_matrix.data.size()):

		output_matrix.data[i] = clamp(output_matrix.data[i], -10.0, 10.0)
		output_matrix.data[i] = tanh(output_matrix.data[i])
		

		if is_nan(output_matrix.data[i]) or is_inf(output_matrix.data[i]):
			output_matrix.data[i] = 0.0

	return output_matrix




func create_input_matrix(_next_layer) -> Float32Matrix:
	var matrix : Float32Matrix = Float32Matrix.new()
	matrix.x = neurons.size()
	matrix.y = 1

	for neuron in neurons:
		matrix.set_value(Vector2i(neuron.neuronIndex, 0), neuron.value)


	return matrix




func create_weight_matrix(next_layer: HiddenLayer) -> Float32Matrix:
	var matrix: Float32Matrix = Float32Matrix.new()
	matrix.x = next_layer.neurons.size()
	matrix.y = neurons.size()

	for i in range(next_layer.neurons.size()):
		for j in range(neurons.size()):
			matrix.set_value(Vector2i(i, j), neurons[j].weights[i])

	return matrix



func set_output_values(next_layer: HiddenLayer, output_matrix: Float32Matrix) -> void:
	for i in range(next_layer.neurons.size()):
		next_layer.neurons[i].value = output_matrix.get_value(Vector2i(i, 0)) 
		if next_layer.neurons[i].value == 0.0:
			next_layer.neurons[i].value = 0.1  
		elif next_layer.neurons[i].value == 1.0:
			next_layer.neurons[i].value = 0.99 
		elif next_layer.neurons[i].value == -1.0:
			next_layer.neurons[i].value = -0.99 




func _create_biases():
	for neuron in neurons:
		neuron.bias = randf_range(-1.0, 1.0)
		if neuron.bias == 0.0:
			neuron.bias = 0.1 





func create_random_bias_matrix() -> Float32Matrix:
	var bias_matrix: Float32Matrix = Float32Matrix.new()
	bias_matrix.x = neurons.size()
	bias_matrix.y = 1

	for i in range(neurons.size()):
		var bias_value = randf_range(-1.0, 1.0)
		bias_matrix.set_value(Vector2i(i, 0), bias_value)
		if bias_value == 0.0:
			bias_value = 0.1
	return bias_matrix

func calculate_error_term(target: Array, outputNeuronErrorTerm: Array) -> void:
	neuronErrorTerms.clear()
	match layertype:
		"output":

			for i in range(neurons.size()):
				var neuron = neurons[i]

				neuron.value = clamp(neuron.value, -0.99, 0.99)
				var derivative = 1.0 - (neuron.value * neuron.value)
				neuron.errorTerm = derivative * (target[i] - neuron.value)
				if is_nan(neuron.errorTerm) or is_inf(neuron.errorTerm):
					neuron.errorTerm = 0.001
				neuronErrorTerms.append(neuron.errorTerm)

		"hidden":

			for i in range(neurons.size()):
				var neuron = neurons[i]
				var sumError = 0.0

				for j in range(outputNeuronErrorTerm.size()):
					if j < neuron.weights.size():
						sumError += neuron.weights[j] * outputNeuronErrorTerm[j]

				neuron.value = clamp(neuron.value, -0.99, 0.99)
				var derivative = 1.0 - (neuron.value * neuron.value)
				neuron.errorTerm = derivative * sumError

				if is_nan(neuron.errorTerm) or is_inf(neuron.errorTerm):
					neuron.errorTerm = 0.001
				neuronErrorTerms.append(neuron.errorTerm)

func _update_weights(learning_rate: float, layerAmount: int, next_layer: HiddenLayer) -> void:
	if layerIndex == layerAmount - 1:
		pass
	else:

		for neuron in neurons:
			var weightChange: Array = []
			for i in range(neuron.weights.size()):
				var connectedNeuron = next_layer.neurons[i]

				var weightChangeValue = learning_rate * connectedNeuron.errorTerm * neuron.value
				weightChange.append(weightChangeValue)
				neuron.weights[i] += weightChangeValue
				neuron.weights[i] = clamp(neuron.weights[i], -5.0, 5.0)
				if is_nan(neuron.weights[i]) or is_inf(neuron.weights[i]):
					neuron.weights[i] = randf_range(-0.1, 0.1)


		
func _update_biases(learning_rate: float) -> void:
	for neuron in neurons:

		var bias_change = learning_rate * neuron.errorTerm

		if is_nan(bias_change) or is_inf(bias_change):
			bias_change = 0.0
		neuron.bias += bias_change
		neuron.bias = clamp(neuron.bias, -5.0, 5.0)
		if is_nan(neuron.bias) or is_inf(neuron.bias):
			neuron.bias = randf_range(-0.1, 0.1)


func _update_neuron_color(colorGrad: GradientTexture1D) -> void:

	for neuron in neurons:
		var normalizedValue: float = (neuron.value + 1.0) / 2.0 



		if colorGrad:
			var neuronColorValue: int = int(normalizedValue * 256)

			var colorValue: Color = colorGrad.gradient.sample(neuronColorValue).lerp(Color(1, 1, 1), 0.5)
			neuron.neuronVisual.modulate = colorValue
