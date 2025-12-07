using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks
{
	public class MLP : Model
	{
		public MLP(int inputs, List<int> outputs, List<Func<Value, Value>>? activations = null, List<WeightInitMode>? weightInitModes = null)
		{
			List<int> layer_sizes = [inputs, .. outputs];
			for (int i = 0; i < outputs.Count; i++)
			{
				forward_layers.Add(new LinearLayer(
					layer_sizes[i],
					layer_sizes[i + 1],
					activations?[i] ?? Functional.ReLU
					, weightInitModes?[i] ?? WeightInitMode.Kaiming
				));
			}
			param_layers = [..forward_layers];
		}
	}
}
