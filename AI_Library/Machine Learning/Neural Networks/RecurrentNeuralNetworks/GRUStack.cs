using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks
{
	public class GRUStack : RNNModel
	{
		private List<GRU> gru_layers;
		private GRU gru_layer_1;
		private LinearLayer output_layer;
		public GRUStack(int network_depth, int input_size, int hidden_size, int output_size) 
		{
			gru_layer_1 = new GRU(input_size, hidden_size);
			gru_layers = new List<GRU>(network_depth-1);
			for (int i = 0; i < network_depth - 1; i++) gru_layers.Add(new GRU(hidden_size, hidden_size));
			output_layer = new LinearLayer(hidden_size, output_size);
			param_layers = [gru_layer_1, .. gru_layers, output_layer];
		}
		public override (List<Value>, List<List<Value>>) Forward(List<Value> x, List<List<Value>> hidden_state)
		{
			List<List<Value>> hiddens = new List<List<Value>>();
			List<Value> output = gru_layer_1.Forward(x, hidden_state[0]);
			hiddens.Add([..output]);
			for (int i = 0; i < gru_layers.Count; i++)
			{
				output = gru_layers[i].Forward(output, hidden_state[i + 1]);
				hiddens.Add([..output]);
			}

			return (output_layer.Forward(output), hiddens);
		}
	}
}
