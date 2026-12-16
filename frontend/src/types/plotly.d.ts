declare module "plotly.js-dist-min" {
  namespace Plotly {
    type Data = Record<string, any>;
    type Layout = Record<string, any>;
    type Config = Record<string, any>;
  }
  const Plotly: {
    react: (
      root: HTMLElement,
      data: Plotly.Data[],
      layout?: Partial<Plotly.Layout>,
      config?: Partial<Plotly.Config>
    ) => Promise<void>;
    purge: (root: HTMLElement) => void;
    Plots: {
      resize: (root: HTMLElement) => void;
    };
  };
  export default Plotly;
}
